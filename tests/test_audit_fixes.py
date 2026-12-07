"""Regression tests for the 2026-09-08 audit fixes.

Each test pins one defect against the ENGINE, not against the previous phi:

  * animal and repeat-crop deliveries land at the midnight ending day d when
    (d + 1 - day0 - first) is a non-negative multiple of the interval
    (torch_env._end_of_day and the official _daily_refresh_*): phi's ramp
    must peak on exactly those nights;
  * a one-shot crop is harvestable from age >= first at any hour, so a
    planting whose harvest day is day 29 is still worth its produce;
  * the own-reward base is MONEY on a terminal step (unsold stock and land
    score zero in the game);
  * the public-info tracker books the town drain of the step that executed,
    so a game where nobody holds anything estimates exactly zero;
  * PLACE-into-shed and DROP are masked when the shed is full (the engine
    no-ops the first and destroys the goods on the second).
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kfarm.rl import spec
from kfarm.rl.torch_env import (TorchVecEnv, K_EMPTY, K_PASTURE, K_PLANT,
                                NP)

COW = spec.ANIMAL_LIST.index("COW")
MILK = spec.PRODUCT_LIST.index("MILK")
WHEAT = spec.PRODUCT_LIST.index("WHEAT")
MELON = spec.CROP_LIST.index("MELON")
WHEAT_C = spec.CROP_LIST.index("WHEAT")
STRAW = spec.CROP_LIST.index("STRAWBERRY")


def mk(n=1, **kw):
    kw.setdefault("phi_liquid", True)
    env = TorchVecEnv(n, device="cpu", obs_mode="v2", market_mode="fast",
                      compile_unit=False, compile_obs=False,
                      compile_step=False, **kw)
    env.reset()
    return env


def pass_actions(env):
    rows = env.rows
    z = lambda k: torch.zeros(rows, k, dtype=torch.long, device=env.device)
    return {"unit_op": torch.full((rows, spec.MAX_UNITS), spec.OP_PASS,
                                  dtype=torch.long, device=env.device),
            "unit_target": z(spec.MAX_UNITS), "unit_qty": z(spec.MAX_UNITS),
            "sell": z(NP), "buy": z(2), "buy_seed": z(5), "buy_animal": z(3),
            "hire": z(1), "land": z(1)}


def at(env, day, hour=0):
    env._day_t.fill_(day)
    env._step_t.fill_(day * 24 + hour)


def phi(env):
    return env._phi(melt=False)[0, 0].item()


# ------------------------------------------------- animal delivery phase

def test_animal_ramp_peaks_on_the_engine_delivery_nights():
    """Drive the REAL env: a fed cow placed on day 0, no stream terms, so
    phi = cost + ramp x price. The engine's yieldu tells us which nights
    delivered; phi's ramp at hour 23 must be near full on exactly those
    nights and near half (interval 2) on the others."""
    env = mk(phi_stream_beta=0.0, phi_manure_beta=0.0, phi_tile_discount=1.0)
    t = int((env.kind[0, 0] == K_EMPTY).nonzero()[0])
    env.kind[0, 0, t] = K_PASTURE
    env.animal[0, 0, t] = COW + 1
    env.day0[0, 0, t] = 0
    delivered, ramp_at_23 = [], {}
    for step in range(12 * 24):
        env.tended[0, 0, t] = True             # fed today, every day
        env.cared[0, 0, t] = False
        if step % 24 == 23:
            ramp_at_23[step // 24] = phi(env) - float(env.money[0, 0]) - 400.0
        held_before = int(env.yieldu[0, 0, t])
        env.step(pass_actions(env))
        if int(env.yieldu[0, 0, t]) > held_before:
            delivered.append(step // 24)         # the day whose midnight fired
        env.yieldu[0, 0, t] = 0                  # keep the tile empty
    assert delivered == [7, 9, 11], delivered    # engine truth
    # the ramp is priced on the liquidation curve (a shade under the quote),
    # so compare against bands, not the quote itself
    price = float(env.prices()[0, MILK])
    for day, val in ramp_at_23.items():
        frac = val / price
        if day in delivered:
            assert frac > 0.8, (day, frac)
        elif day >= 8:
            assert 0.3 < frac < 0.6, (day, frac)


def test_repeat_crop_ramp_peaks_on_the_engine_harvest_nights():
    """Same check for a strawberry (first 10, interval 2): sown day 0 and
    watered daily, the engine adds a unit at the ends of days 9, 11, 13, 15."""
    env = mk(phi_stream_beta=1.0, phi_crop_streams=True,
             phi_crop_produce_only=True, phi_manure_beta=0.0)
    t = int((env.kind[0, 0] == K_EMPTY).nonzero()[0])
    env.kind[0, 0, t] = K_PLANT
    env.crop[0, 0, t] = STRAW
    env.day0[0, 0, t] = 0
    env.consec[0, 0, t] = 0
    delivered, val_at_23 = [], {}
    for step in range(16 * 24):
        env.tended[0, 0, t] = True               # watered today
        if step % 24 == 23:
            val_at_23[step // 24] = phi(env) - float(env.money[0, 0])
        held_before = int(env.yieldu[0, 0, t])
        env.step(pass_actions(env))
        if int(env.yieldu[0, 0, t]) > held_before:
            delivered.append(step // 24)
    assert delivered == [9, 11, 13, 15], delivered
    # phi must not fall across a NON-delivery midnight (the old phase paid a
    # phantom -1 unit on every such night); across a delivery it may drop by
    # at most the deliberate one-unit ramp overcount
    price = float(env.prices()[0, spec.PRODUCT_LIST.index("STRAWBERRY")])
    for day in range(10, 15):
        drop = val_at_23[day] - val_at_23[day + 1]
        if day in delivered:
            assert drop < 1.05 * price, (day, drop / price)
        else:
            assert drop < 0.05 * price, (day, drop / price)


# ------------------------------------------------- late-season horizon

def test_a_harvest_that_lands_on_day_29_still_counts():
    """Melon needs 10 days: sown on day 19 it is harvestable on day 29 (age
    >= first, any hour) and can be sold that day. Six standing units on day
    29 are worth six units, not zero. Wheat sown on day 27 likewise."""
    e = mk(phi_stream_beta=1.0, phi_crop_streams=True)
    at(e, 29)
    t = int((e.kind[0, 0] == K_EMPTY).nonzero()[0])
    e.kind[0, 0, t] = K_PLANT
    e.crop[0, 0, t] = MELON
    e.day0[0, 0, t] = 19
    e.yieldu[0, 0, t] = 6
    melon_px = float(e.prices()[0, spec.PRODUCT_LIST.index("MELON")])
    assert phi(e) - float(e.money[0, 0]) - 80.0 > 5.0 * melon_px

    w = mk(phi_stream_beta=1.0, phi_crop_streams=True)
    at(w, 29)
    t = int((w.kind[0, 0] == K_EMPTY).nonzero()[0])
    w.kind[0, 0, t] = K_PLANT
    w.crop[0, 0, t] = WHEAT_C
    w.day0[0, 0, t] = 27
    w.yieldu[0, 0, t] = 1
    assert phi(w) - float(w.money[0, 0]) - 10.0 > 15.0


def test_an_animals_last_sellable_delivery_is_credited():
    """A cow placed on day 21 delivers at the midnight ending day 28 (sold on
    day 29): the stream must count exactly that one delivery, not zero."""
    e = mk(phi_stream_beta=1.0, phi_stream_tiers=True,
           phi_animal_produce_only=True, phi_manure_beta=0.0)
    at(e, 21)
    t = int((e.kind[0, 0] == K_EMPTY).nonzero()[0])
    e.kind[0, 0, t] = K_PASTURE
    e.animal[0, 0, t] = COW + 1
    e.day0[0, 0, t] = 21
    price = float(e.prices()[0, MILK])
    got = phi(e) - float(e.money[0, 0])
    assert 0.8 * price < got < 1.3 * price, got / price
    # one day later it can no longer deliver before the last sellable night
    late = mk(phi_stream_beta=1.0, phi_stream_tiers=True,
              phi_animal_produce_only=True, phi_manure_beta=0.0)
    at(late, 22)
    t = int((late.kind[0, 0] == K_EMPTY).nonzero()[0])
    late.kind[0, 0, t] = K_PASTURE
    late.animal[0, 0, t] = COW + 1
    late.day0[0, 0, t] = 22
    assert abs(phi(late) - float(late.money[0, 0])) < 1e-6


# ------------------------------------------------- own term at the bell

def test_own_reward_writes_off_unsold_stock_at_the_terminal():
    """gap 0, beta 1, own_src wealth: the summed own reward over an episode
    must equal pot(final MONEY) - pot(initial wealth). A seat that starts
    with 30 milk and never sells ends with 3000 coins, so the sum is
    -pot(initial wealth): the stock is written off, not paid."""
    env = mk(reward_mode="margin_econ", margin_econ_symlog=True,
             margin_econ_pot="sqrt", margin_econ_beta=1.0,
             margin_econ_gap_coef=0.0, margin_econ_sign_coef=0.0,
             margin_econ_own_src="wealth", econ_melt_turns=0,
             phi_terminal_zero=True, episode_steps=48)
    env.shed[0, 0, MILK] = 30
    # re-seed the potentials so the poke itself is not a reward
    own0 = ((env._own_base(env._phi()) - env.starting_money) / 1000.0) \
        .to(torch.float32)
    env._own_pot_prev.copy_(env._own_pot_fn(own0))
    env._phi_prev.copy_(env._phi())
    pot0 = float(env._own_pot_fn(own0)[0, 0])
    assert pot0 > 0.5
    total = 0.0
    for _ in range(47):
        _, _, r, d, _ = env.step(pass_actions(env))
        total += float(r.view(-1, 2)[0, 0])
        if bool(d.view(-1)[0]):
            break
    assert abs(total - (0.0 - pot0)) < 1e-4, (total, -pot0)


def test_own_base_terminal_mask_returns_money():
    env = mk(margin_econ_own_src="wealth", n=2)
    env.shed[:, :, MILK] = 20
    term = torch.tensor([True, False])
    out = env._own_base(env._phi(), terminal=term)
    assert torch.equal(out[0].to(env.money.dtype), env.money[0])
    assert (out[1] > env.money[1]).all()


# ------------------------------------------------- tracker phase

def test_tracker_estimates_zero_when_nobody_holds_anything():
    """No actions, two bakeries unlocked: the town drain is the only thing
    moving the market. Booked on the right step it cancels exactly and the
    opponent estimate stays at zero; booked a step late it read a phantom
    3 units of wheat and egg on three steps out of four."""
    env = mk()
    bakery = spec.SHOP_LIST.index("BAKERY")
    env.shops[0, bakery] = 2
    env._observe()                               # take the first snapshot
    for _ in range(48):
        env.step(pass_actions(env))
    assert env.opp_est.abs().max().item() < 1e-6, env.opp_est[0]


# ------------------------------------------------- full-shed masks

def test_place_and_drop_are_masked_when_the_shed_is_full():
    env = mk()
    env.shed[0, 0, WHEAT] = env.shed_capacity          # full
    env.uinv[0, 0, 0, MILK] = 1                        # farmer carries 1 milk
    assert bool(env.is_shed_tile[env.pos[0, 0, 0]])    # spawn tile touches the shed
    m = spec.compute_masks2_t(env)
    assert not bool(m["unit_verb"][0, 0, spec.V_DROP])
    assert not bool(m["unit_verb"][0, 0, spec.V_PLACE0 + MILK])
    env.shed[0, 0, WHEAT] = env.shed_capacity - 1      # one slot free
    m = spec.compute_masks2_t(env)
    assert bool(m["unit_verb"][0, 0, spec.V_DROP])
    assert bool(m["unit_verb"][0, 0, spec.V_PLACE0 + MILK])

"""The opponent-holdings tracker may only subtract the part of MY outflow the
public ledger could see.

Two engine rules move my stock without moving the market inventory: a sell
once the price is at the floor (inventory stops accruing, torch_env :493) and
the midnight shed-overflow discard (:2712). The ledger is d(minv) + drain, so
on those steps my full outflow minus a zero ledger read as a NEGATIVE
opponent sale, which the update booked as opponent production. Measured on
the u2000 log_nosign policy: +46 units/game of phantom opponent stock from
floor sales and +7 from the overflow, drifting to +60 by day 29 on a true
level of about 63. Fixed 2026-09-13 by capping my outflow at what registered,
on exactly those steps. Every input is public or mine.
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kfarm.rl import spec
from kfarm.rl.torch_env import TorchVecEnv, NP

WOOL = spec.PRODUCT_LIST.index("WOOL")
WHEAT = spec.PRODUCT_LIST.index("WHEAT")


def mk():
    env = TorchVecEnv(1, device="cpu", obs_mode="v2", market_mode="fast",
                      compile_unit=False, compile_obs=False, compile_step=False,
                      phi_liquid=True)
    env.reset()
    env._observe()                       # take the tracker's first snapshot
    return env


def pass_actions(env):
    rows = env.rows
    z = lambda k: torch.zeros(rows, k, dtype=torch.long, device=env.device)
    return {"unit_op": torch.full((rows, spec.MAX_UNITS), spec.OP_PASS,
                                  dtype=torch.long, device=env.device),
            "unit_target": z(spec.MAX_UNITS), "unit_qty": z(spec.MAX_UNITS),
            "sell": z(NP), "buy": z(2), "buy_seed": z(5), "buy_animal": z(3),
            "hire": z(1), "land": z(1)}


def step_quiet(env):
    """One step with no drain tick: after it t_prev is 1, so the next step
    sees no town or shop drain and the ledger moves only on trades."""
    env.step(pass_actions(env))


def test_my_floor_sale_does_not_become_opponent_stock():
    env = mk()
    step_quiet(env)
    env.shed[0, 0, WOOL] = 40
    # push the wool book to the floor: index >= floor_idx quotes 1 coin
    env.minv[0, WOOL] = env.tab_lo + int(env.floor_idx[WOOL]) + 3
    assert int(env.prices()[0, WOOL]) == 1
    env._pub_prev = env._snap_public()   # the poke itself is not a step
    base = env.opp_est.clone()
    minv0 = int(env.minv[0, WOOL])
    a = pass_actions(env)
    a["sell"][0, WOOL] = 20              # row 0 = seat 0
    env.step(a)
    assert int(env.shed[0, 0, WOOL]) == 20          # the sale executed
    assert int(env.minv[0, WOOL]) == minv0          # the engine rule: no accrual at the floor
    # before the fix this read +20: my invisible sale, booked as their production
    assert abs(float(env.opp_est[0, 0, WOOL] - base[0, 0, WOOL])) < 1e-6


def test_my_midnight_overflow_does_not_become_opponent_stock():
    env = mk()
    for _ in range(23):                  # walk to hour 23 without touching the clock
        env.step(pass_actions(env))
    env.shed[0, 0, WHEAT] = env.shed_capacity        # full
    env.uinv[0, 0, 0, WHEAT] = 5                     # farmer carries 5 wheat
    env._pub_prev = env._snap_public()
    base = env.opp_est.clone()
    env.step(pass_actions(env))                      # this step runs the midnight dump
    assert int(env.uinv[0, 0, 0, WHEAT]) == 0        # dumped ...
    assert int(env.shed[0, 0, WHEAT]) == env.shed_capacity   # ... and discarded, none fit
    # before the fix this read +5
    assert abs(float(env.opp_est[0, 0, WHEAT] - base[0, 0, WHEAT])) < 1e-6


def test_ordinary_attribution_is_untouched():
    """Away from the floor the update must be exactly what it was: my own
    sale leaves their estimate alone, and THEIR sale is taken off it."""
    env = mk()
    step_quiet(env)
    env.shed[0, 0, WOOL] = 30
    env.shed[0, 1, WOOL] = 30
    assert int(env.prices()[0, WOOL]) > 1
    env._pub_prev = env._snap_public()
    env.opp_est[0, 0, WOOL] = 15.0       # I currently think they hold 15
    minv0 = int(env.minv[0, WOOL])
    a = pass_actions(env)
    a["sell"][0, WOOL] = 10              # I sell 10 ...
    a["sell"][1, WOOL] = 10              # ... and so do they
    env.step(a)
    assert int(env.minv[0, WOOL]) == minv0 + 20     # both registered
    # ledger 20, my visible outflow 10, so their sale is 10: 15 -> 5
    assert abs(float(env.opp_est[0, 0, WOOL]) - 5.0) < 1e-6


def test_nobody_holding_anything_still_reads_zero():
    """The audit's town-drain test must keep passing under the cap."""
    env = mk()
    bakery = spec.SHOP_LIST.index("BAKERY")
    env.shops[0, bakery] = 2
    env._pub_prev = env._snap_public()
    for _ in range(48):
        env.step(pass_actions(env))
    assert env.opp_est.abs().max().item() < 1e-6, env.opp_est[0]

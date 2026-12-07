"""Behavioural contract of the crop streams.

phi priced a crop's yieldu as if it were stock in the shed, but HARVEST needs
`age >= first_yield_day` (:1136). A one-shot crop is handed yieldu=1 the
instant it is planted (:1177), so a melon paid its whole 250 on the planting
turn for a unit that cannot be touched for ten days and that two missed
waterings destroy. Meanwhile the only two crops that yield repeatedly paid
NOTHING at planting, because their yieldu starts at 0. Measured, the incentive
ran backwards against the economics:

    crop        yields   net worth   phi paid at planting
    strawberry       4        +380                      0
    tomato           4        +190                      0
    melon            1        +170                   +250
    carrot           1         +15                    +35
    wheat            1         +15                    +25

These tests pin the fix: ripeness scales an unharvestable unit, repeat-yielding
crops carry their remaining harvests forward, the water+fertilise doubling is
credited only when both are true, and nothing that cannot ripen before the bell
is worth anything.
"""

import sys

import torch

sys.path.insert(0, ".")

from kfarm.rl import spec
from kfarm.rl.torch_env import TorchVecEnv, K_EMPTY, K_PLANT

WHEAT = spec.CROP_LIST.index("WHEAT")
MELON = spec.CROP_LIST.index("MELON")
TOMATO = spec.CROP_LIST.index("TOMATO")
STRAW = spec.CROP_LIST.index("STRAWBERRY")


def mk(**kw):
    kw.setdefault("phi_stream_beta", 1.0)
    kw.setdefault("phi_crop_streams", True)
    env = TorchVecEnv(1, device="cpu", obs_mode="v2", market_mode="fast",
                      compile_unit=False, compile_obs=False,
                      compile_step=False, phi_liquid=True, **kw)
    env.reset()
    return env


def at(env, day, hour=0):
    env._day_t.fill_(day)
    env._step_t.fill_(day * 24 + hour)


def plant(env, c, day0, held=0, watered=False, fert=False):
    t = int((env.kind[0, 0] == K_EMPTY).nonzero()[0])
    env.kind[0, 0, t] = K_PLANT
    env.crop[0, 0, t] = c
    env.day0[0, 0, t] = day0
    env.yieldu[0, 0, t] = held
    env.tended[0, 0, t] = watered
    env.fert_until[0, 0, t] = (int(env._day_t[0]) + 2) if fert else -1
    return t


def worth(env):
    """Value of the tile contents above the money held."""
    return env._phi(melt=False)[0, 0].item() - float(env.money[0, 0])


def bare(day, **kw):
    e = mk(**kw)
    at(e, day)
    return worth(e)


# ------------------------------------------------------------- ripeness

def test_planting_a_one_shot_crop_no_longer_pays_up_front():
    """A melon's unit cannot be harvested for ten days. Planting it must pay
    its seed cost and nothing more."""
    off = mk(phi_crop_streams=False)
    at(off, 6)
    plant(off, MELON, 6, held=1)
    on = mk()
    at(on, 6)
    plant(on, MELON, 6, held=1)
    assert worth(off) > 300, worth(off)          # the old +250 lump
    assert abs(worth(on) - 80.0) < 1.0, worth(on)   # seed cost alone


def test_ripeness_climbs_to_full_by_the_first_yield_day():
    vals = [worth_of_melon(d) for d in (6, 8, 10, 12, 14, 16)]
    assert vals[0] < 1.0
    assert all(b >= a for a, b in zip(vals, vals[1:])), vals
    assert vals[-1] > 200, vals[-1]              # ripe: the unit is real


def worth_of_melon(day):
    e = mk()
    at(e, day)
    plant(e, MELON, 6, held=1)
    return worth(e) - 80.0


def test_ripeness_moves_every_turn():
    a = [worth_of_melon_at(10, h) for h in (0, 8, 16, 23)]
    assert all(b > x for x, b in zip(a, a[1:])), a


def worth_of_melon_at(day, hour):
    e = mk()
    at(e, day, hour)
    plant(e, MELON, 6, held=1)
    return worth(e)


def test_a_crop_that_cannot_ripen_is_worth_nothing():
    """A melon needs ten days; planted on day 25 it can never be harvested."""
    e = mk()
    at(e, 25)
    plant(e, MELON, 25, held=1)
    assert abs(worth(e) - 80.0) < 1e-6, worth(e)


def test_a_fast_crop_planted_late_still_counts():
    """Wheat ripens in two days, so a day-25 planting is fine and must ripen
    normally. The gate has to be per crop, not a blanket late-game cut-off:
    a melon sown the same day can never arrive and must stay at zero for the
    rest of the season."""
    def seen_on(day, c, seed):
        e = mk()
        at(e, day)
        plant(e, c, 25, held=1)
        return worth(e) - seed
    assert seen_on(25, WHEAT, 10) < 1.0            # ramp starts at zero
    assert seen_on(27, WHEAT, 10) > 15.0           # and ripens on schedule
    for day in (25, 27, 29):
        assert seen_on(day, MELON, 80) < 1e-6, day  # never, at any point


# ------------------------------------------------------ forward harvests

def test_repeat_crops_carry_their_remaining_harvests():
    """Strawberry yields four times; planting one must be visibly worth more
    than its seed, which is what phi missed entirely."""
    e = mk()
    at(e, 6)
    plant(e, STRAW, 6)
    assert worth(e) - 100.0 > 200, worth(e) - 100.0


def test_one_shot_crops_get_no_forward_stream():
    """Wheat, carrot and melon fire once; that unit is already in yieldu, so
    a forward stream would double-count it."""
    e = mk()
    at(e, 6)
    plant(e, MELON, 6, held=1)
    ripe = mk()
    at(ripe, 16)
    plant(ripe, MELON, 6, held=1)
    # at full ripeness the melon is worth its seed plus exactly one unit
    assert ripe.prices()[0, MELON] * 0.9 < (worth(ripe) - 80.0) + 1.0
    assert worth(ripe) - 80.0 < float(ripe.prices()[0, MELON]) + 1.0


def test_forward_harvests_shrink_as_the_crop_is_used_up():
    """Strawberry sown day 6 yields at the end of days 15, 17, 19, 21 (engine:
    next_day - planted_day - first is a multiple of 2, next_day = day + 1).
    Both samples are taken at the same point in the ramp cycle, so only the
    count differs: three harvests left on day 17 against one on day 21.
    Compared above the 100-coin seed basis, which both carry."""
    early = mk()
    at(early, 17)
    plant(early, STRAW, 6)
    late = mk()
    at(late, 21)
    plant(late, STRAW, 6)
    e, l = worth(early) - 100.0, worth(late) - 100.0
    assert e > 2 * l, (e, l)


def test_forward_harvests_respect_the_bell():
    """Four harvests two days apart do not fit in the last week."""
    room = mk()
    at(room, 6)
    plant(room, STRAW, 6)
    squeezed = mk()
    at(squeezed, 26)
    plant(squeezed, STRAW, 26)
    assert (worth(room) - 100.0) > 3 * (worth(squeezed) - 100.0)


# ---------------------------------------------------------- the doubling

def test_doubling_reads_live_state_not_the_daily_chore():
    """Same rule as the animals: `tended` (watered today) clears every
    midnight, so gating on it made a healthy tile collapse and recover daily.
    What survives is persistent -- an ACTIVE fertiliser window, and the plant
    not having gone a night dry."""
    def v(watered, fert):
        e = mk()
        at(e, 15)                       # next harvest day 16, inside the window
        plant(e, STRAW, 6, watered=watered, fert=fert)
        return worth(e)
    # doing today's watering is worth exactly nothing
    assert abs(v(1, 1) - v(0, 1)) < 1e-9
    assert abs(v(1, 0) - v(0, 0)) < 1e-9
    # an active fertiliser window reaching the next harvest is real state
    assert v(0, 1) - v(0, 0) > 50, v(0, 1) - v(0, 0)


def test_doubling_needs_the_plant_on_track():
    """Two days unwatered and the plant is weeded, so one missed watering
    already means it is off track -- the same third condition the animal
    tending bonus carries ('fed last night')."""
    def v(consec):
        e = mk()
        at(e, 15)                       # next harvest day 16, inside the window
        t = plant(e, STRAW, 6, watered=True, fert=True)
        e.consec[0, 0, t] = consec
        return worth(e)
    ontrack, slipped = v(0), v(1)
    assert ontrack - slipped > 50, (ontrack, slipped)
    # but the remaining harvests survive it, as the milk count does
    assert slipped > 100, slipped


def test_doubling_only_applies_to_repeat_crops():
    """A one-shot crop's single unit is already fixed; watering and
    fertilising it cannot conjure a second."""
    def v(watered, fert):
        e = mk()
        at(e, 8)
        plant(e, MELON, 6, held=1, watered=watered, fert=fert)
        return worth(e)
    assert abs(v(1, 1) - v(0, 0)) < 1e-6


# ------------------------------------------------------------ regression

def test_off_by_default_leaves_phi_alone():
    for day, c, held in ((6, MELON, 1), (12, STRAW, 2), (20, WHEAT, 1)):
        a = mk(phi_crop_streams=False)
        at(a, day)
        plant(a, c, 6, held=held)
        b = TorchVecEnv(1, device="cpu", obs_mode="v2", market_mode="fast",
                        compile_unit=False, compile_obs=False,
                        compile_step=False, phi_liquid=True,
                        phi_stream_beta=1.0)
        b.reset()
        at(b, day)
        plant(b, c, 6, held=held)
        assert abs(worth(a) - worth(b)) < 1e-9, (day, c)


def test_terminal_phi_is_money_under_the_melt():
    e = mk(econ_melt_turns=720, econ_melt_exp=0.5, phi_manure_beta=1.0,
           phi_stream_tiers=True)
    at(e, 29)
    e._step_t.fill_(e.episode_steps - 1)
    plant(e, STRAW, 10, held=3, watered=True, fert=True)
    e.seeds[0, 0, MELON] = 4
    assert abs(e._phi()[0, 0].item() - float(e.money[0, 0])) < 1e-6


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    bad = 0
    for f in fns:
        try:
            f()
            print(f"  ok   {f.__name__}")
        except AssertionError as ex:
            bad += 1
            print(f"  FAIL {f.__name__}: {ex}")
    print(f"\n{len(fns) - bad}/{len(fns)} passed")
    sys.exit(1 if bad else 0)

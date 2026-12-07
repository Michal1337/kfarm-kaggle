"""One-shot crops at max efficiency (phi_crop_oneshot_max).

Standing units in full plus every window watering still to come, capped at
max_yield; a day counts 2 once fertiliser covering it is applied. Read out in
units: linear pricing (phi_liquid off), phi with the plant minus phi with the
tile cleared, divided by the crop price.
"""

import sys

sys.path.insert(0, ".")

from kfarm.rl import spec
from kfarm.rl.torch_env import TorchVecEnv, K_EMPTY, K_PLANT

WHEAT = spec.CROP_LIST.index("WHEAT")
CARROT = spec.CROP_LIST.index("CARROT")
MELON = spec.CROP_LIST.index("MELON")


def mk(on=True):
    env = TorchVecEnv(1, device="cpu", obs_mode="v2", market_mode="fast",
                      compile_unit=False, compile_obs=False, compile_step=False,
                      phi_liquid=False, phi_stream_beta=1.0, phi_crop_streams=True,
                      phi_crop_produce_only=True, phi_crop_oneshot_max=on)
    env.reset()
    return env


def plant(env, crop, day, day0, units, watered=False, fert_until=-1):
    env._day_t.fill_(day)
    env._step_t.fill_(day * 24 + 8)
    t = int((env.kind[0, 0] == K_EMPTY).nonzero()[0])
    env.kind[0, 0, t] = K_PLANT
    env.crop[0, 0, t] = crop
    env.day0[0, 0, t] = day0
    env.yieldu[0, 0, t] = units
    env.tended[0, 0, t] = watered
    env.fert_until[0, 0, t] = fert_until
    env.lifespan[0, 0, t] = (day0 + int(env.c_myd[crop]) + 1) * 24
    env.consec[0, 0, t] = 0
    return t


def units(env, crop, t):
    with_tile = float(env._phi(melt=False)[0, 0])
    k = int(env.kind[0, 0, t])
    env.kind[0, 0, t] = K_EMPTY
    without = float(env._phi(melt=False)[0, 0])
    env.kind[0, 0, t] = k
    return (with_tile - without) / float(env.prices()[0, crop])


def test_planting_credits_the_water_only_maximum():
    # a fresh plant holds 1; the window adds wheat 3 (ages 2-4), carrot 2
    # (ages 2-3), melon 5 of its 7 window days (cap 6)
    for crop, full in ((WHEAT, 4), (CARROT, 3), (MELON, 6)):
        env = mk()
        t = plant(env, crop, day=5, day0=5, units=1, watered=True)
        assert abs(units(env, crop, t) - full) < 1e-6, crop


def test_watering_in_the_window_is_neutral():
    a, b = mk(), mk()
    # wheat age 3: before watering today (2 units) vs after (3 units)
    ta = plant(a, WHEAT, day=8, day0=5, units=2, watered=False)
    tb = plant(b, WHEAT, day=8, day0=5, units=3, watered=True)
    assert abs(units(a, WHEAT, ta) - units(b, WHEAT, tb)) < 1e-6
    assert abs(units(a, WHEAT, ta) - 4.0) < 1e-6


def test_missed_day_costs_a_unit_without_slack():
    # wheat age 3, the age-2 watering was missed: 1 unit + days 3, 4 = 3
    env = mk()
    t = plant(env, WHEAT, day=8, day0=5, units=1, watered=False)
    assert abs(units(env, WHEAT, t) - 3.0) < 1e-6


def test_missed_day_is_free_with_slack():
    # melon age 7, the age-6 watering was missed: 1 unit + 6 days left,
    # capped at 6
    env = mk()
    t = plant(env, MELON, day=9, day0=2, units=1, watered=False)
    assert abs(units(env, MELON, t) - 6.0) < 1e-6


def test_fertiliser_counts_its_days_twice():
    # wheat age 2, fertilised today (covers ages 2-4): 1 + 3 days x 2 = 7,
    # capped at 6
    env = mk()
    t = plant(env, WHEAT, day=7, day0=5, units=1, watered=False, fert_until=9)
    assert abs(units(env, WHEAT, t) - 6.0) < 1e-6
    # carrot age 2, one fertilised day of two: 1 + 2 + 1 = 4 = cap
    env = mk()
    t = plant(env, CARROT, day=7, day0=5, units=1, watered=False, fert_until=7)
    assert abs(units(env, CARROT, t) - 4.0) < 1e-6


def test_window_days_past_the_season_do_not_count():
    # wheat planted on day 27: window ages 2-4 = days 29-31, only day 29 is
    # in the season -> 1 + 1
    env = mk()
    t = plant(env, WHEAT, day=27, day0=27, units=1, watered=True)
    assert abs(units(env, WHEAT, t) - 2.0) < 1e-6


def test_a_crop_that_cannot_ripen_is_worth_nothing():
    env = mk()
    t = plant(env, MELON, day=22, day0=22, units=1, watered=True)
    assert abs(units(env, MELON, t)) < 1e-6


def test_off_leaves_the_old_valuation():
    a, b = mk(on=False), mk(on=True)
    ta = plant(a, WHEAT, day=5, day0=5, units=1, watered=True)
    tb = plant(b, WHEAT, day=5, day0=5, units=1, watered=True)
    assert units(a, WHEAT, ta) < 1.0 < units(b, WHEAT, tb)

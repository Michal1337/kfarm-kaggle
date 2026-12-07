"""Recurring crops at max efficiency (phi_crop_recur_max) and the first-cycle
ramp fix (phi_first_cycle_fix), crops and animals.

Read out in units: linear pricing (phi_liquid off), phi with the tile minus
phi with it cleared, divided by the product price.
"""

import sys

sys.path.insert(0, ".")

from kfarm.rl import spec
from kfarm.rl.torch_env import TorchVecEnv, K_EMPTY, K_PLANT, K_PASTURE

TOMATO = spec.CROP_LIST.index("TOMATO")
STRAWBERRY = spec.CROP_LIST.index("STRAWBERRY")
COW = spec.ANIMAL_LIST.index("COW")
MILK = spec.PRODUCT_LIST.index("MILK")


def mk(recur=True, fix=True):
    env = TorchVecEnv(1, device="cpu", obs_mode="v2", market_mode="fast",
                      compile_unit=False, compile_obs=False, compile_step=False,
                      phi_liquid=False, phi_stream_beta=1.0, phi_crop_streams=True,
                      phi_crop_produce_only=True, phi_animal_produce_only=True,
                      phi_crop_recur_max=recur, phi_first_cycle_fix=fix)
    env.reset()
    return env


def at(env, day, hour):
    env._day_t.fill_(day)
    env._step_t.fill_(day * 24 + hour)


def crop_tile(env, crop, day0, held=0, fert_until=-1):
    t = int((env.kind[0, 0] == K_EMPTY).nonzero()[0])
    env.kind[0, 0, t] = K_PLANT
    env.crop[0, 0, t] = crop
    env.day0[0, 0, t] = day0
    env.yieldu[0, 0, t] = held
    env.fert_until[0, 0, t] = fert_until
    env.lifespan[0, 0, t] = -1
    env.consec[0, 0, t] = 0
    return t


def units(env, t, product):
    with_tile = float(env._phi(melt=False)[0, 0])
    k, a = int(env.kind[0, 0, t]), int(env.animal[0, 0, t])
    env.kind[0, 0, t] = K_EMPTY
    env.animal[0, 0, t] = 0
    without = float(env._phi(melt=False)[0, 0])
    env.kind[0, 0, t], env.animal[0, 0, t] = k, a
    return (with_tile - without) / float(env.prices()[0, product])


def test_stream_counts_remaining_productions():
    # tomato planted day 2: productions land at the end of ages 7-10. On the
    # morning of age 8 one has landed, three remain; hour 0 = no ramp yet.
    env = mk()
    at(env, 10, 0)
    t = crop_tile(env, TOMATO, day0=2)
    assert abs(units(env, t, TOMATO) - 3.0) < 1e-6


def test_fertiliser_doubles_every_covered_production():
    # fertiliser covering days 10-12 covers all three remaining tomato
    # productions (nights 10, 11, 12): 3 + 3
    env = mk()
    at(env, 10, 0)
    t = crop_tile(env, TOMATO, day0=2, fert_until=12)
    assert abs(units(env, t, TOMATO) - 6.0) < 1e-6
    # the old rule doubled only the next one: 3 + 1
    old = mk(recur=False)
    at(old, 10, 0)
    t = crop_tile(old, TOMATO, day0=2, fert_until=12)
    assert abs(units(old, t, TOMATO) - 4.0) < 1e-6
    # strawberry (every other day) on the morning of age 11, production due
    # tonight: covered days 13-15 hold two of its three remaining: 3 + 2,
    # plus the ramp, halfway through its 2-day cycle toward a size-2
    # production: 0.5 x 2
    env = mk()
    at(env, 13, 0)
    t = crop_tile(env, STRAWBERRY, day0=2, fert_until=15)
    assert abs(units(env, t, STRAWBERRY) - 6.0) < 1e-6


def test_ramp_respects_the_held_cap():
    # tomato mid-day before a fertilised production (size 2), halfway there:
    # holding 3 only 1 fits -> ramp 0.5; after collecting, 2 fit -> ramp 1.0
    full, empty = mk(), mk()
    at(full, 10, 12)
    at(empty, 10, 12)
    tf = crop_tile(full, TOMATO, day0=2, held=3, fert_until=12)
    te = crop_tile(empty, TOMATO, day0=2, held=0, fert_until=12)
    assert abs(units(full, tf, TOMATO) - (3 + 6 + 0.5)) < 1e-6
    assert abs(units(empty, te, TOMATO) - (0 + 6 + 1.0)) < 1e-6


def test_first_cycle_crop_ramp_has_no_false_drop():
    # tomato planted day 2, first production at the end of day 9 (age 7):
    # the ramp must not fall across the midnight into day 9
    for fix, drop in ((True, False), (False, True)):
        a, b = mk(fix=fix), mk(fix=fix)
        at(a, 8, 23)
        at(b, 9, 0)
        ta = crop_tile(a, TOMATO, day0=2)
        tb = crop_tile(b, TOMATO, day0=2)
        d = units(b, tb, TOMATO) - units(a, ta, TOMATO)
        assert (d < -0.5) == drop, (fix, d)
        if fix:
            assert abs(d - 1.0 / 192) < 1e-6          # one hour of an 8-day ramp


def test_first_cycle_animal_ramp_has_no_false_drop():
    # cow placed day 2, first delivery at the end of day 9
    for fix, drop in ((True, False), (False, True)):
        envs = []
        for day, hour in ((8, 23), (9, 0)):
            e = TorchVecEnv(1, device="cpu", obs_mode="v2", market_mode="fast",
                            compile_unit=False, compile_obs=False, compile_step=False,
                            phi_liquid=False, phi_stream_beta=0.0,
                            phi_animal_produce_only=True, phi_first_cycle_fix=fix)
            e.reset()
            at(e, day, hour)
            t = int((e.kind[0, 0] == K_EMPTY).nonzero()[0])
            e.kind[0, 0, t] = K_PASTURE
            e.animal[0, 0, t] = COW + 1
            e.day0[0, 0, t] = 2
            envs.append((e, t))
        d = units(*envs[1], MILK) - units(*envs[0], MILK)
        assert (d < -0.3) == drop, (fix, d)
        if fix:
            assert abs(d - 1.0 / 192) < 1e-6

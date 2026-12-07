"""Goods-only value (phi_goods_only): money plus what the farm physically
holds, crops and animals alike, nothing forecast.

Read out in units: linear pricing (phi_liquid off), phi with the good minus
phi without it, divided by the product price.
"""

import sys

sys.path.insert(0, ".")

from kfarm.rl import spec
from kfarm.rl.torch_env import TorchVecEnv, K_EMPTY, K_PLANT, K_PASTURE

COW = spec.ANIMAL_LIST.index("COW")
MILK = spec.PRODUCT_LIST.index("MILK")
FERT = spec.PRODUCT_LIST.index("FERTILIZER")
WHEAT = spec.CROP_LIST.index("WHEAT")
MELON = spec.CROP_LIST.index("MELON")
TOMATO = spec.CROP_LIST.index("TOMATO")


def mk(goods=True):
    env = TorchVecEnv(1, device="cpu", obs_mode="v2", market_mode="fast",
                      compile_unit=False, compile_obs=False, compile_step=False,
                      phi_liquid=False, phi_goods_only=goods,
                      phi_animal_produce_only=True, phi_crop_produce_only=True)
    env.reset()
    return env


def at(env, day, hour=0):
    env._day_t.fill_(day)
    env._step_t.fill_(day * 24 + hour)


def free_tile(env):
    return int((env.kind[0, 0] == K_EMPTY).nonzero()[0])


def cow(env, day0, held=0, manure=False):
    t = free_tile(env)
    env.kind[0, 0, t] = K_PASTURE
    env.animal[0, 0, t] = COW + 1
    env.day0[0, 0, t] = day0
    env.yieldu[0, 0, t] = held
    env.fert_avail[0, 0, t] = manure
    return t


def plant(env, crop, day0, units):
    t = free_tile(env)
    env.kind[0, 0, t] = K_PLANT
    env.crop[0, 0, t] = crop
    env.day0[0, 0, t] = day0
    env.yieldu[0, 0, t] = units
    env.lifespan[0, 0, t] = -1
    return t


def tile_units(env, t, product):
    with_tile = float(env._phi(melt=False)[0, 0])
    k, a = int(env.kind[0, 0, t]), int(env.animal[0, 0, t])
    env.kind[0, 0, t] = K_EMPTY
    env.animal[0, 0, t] = 0
    without = float(env._phi(melt=False)[0, 0])
    env.kind[0, 0, t], env.animal[0, 0, t] = k, a
    return (with_tile - without) / float(env.prices()[0, product])


def test_an_animal_is_worth_only_what_it_has_produced():
    # a placed cow half a day before its first delivery: nothing yet. The
    # forecasting phi would show the ramp toward that delivery.
    env, old = mk(), mk(goods=False)
    for e in (env, old):
        at(e, 9, 12)
    t, to = cow(env, day0=2), cow(old, day0=2)
    assert abs(tile_units(env, t, MILK)) < 1e-9
    assert tile_units(old, to, MILK) > 0.5


def test_standing_product_and_manure_count_in_full():
    env = mk()
    at(env, 12, 6)
    t = cow(env, day0=2, held=3)
    assert abs(tile_units(env, t, MILK) - 3.0) < 1e-9
    # the dropped manure unit is fertiliser that exists: one unit
    before = float(env._phi(melt=False)[0, 0])
    env.fert_avail[0, 0, t] = True
    after = float(env._phi(melt=False)[0, 0])
    assert abs((after - before) / float(env.prices()[0, FERT]) - 1.0) < 1e-9


def test_one_shot_units_count_in_full_from_planting():
    env = mk()
    at(env, 5, 1)
    t = plant(env, WHEAT, day0=5, units=1)
    assert abs(tile_units(env, t, WHEAT) - 1.0) < 1e-9     # no ripeness scaling
    env.yieldu[0, 0, t] = 3
    assert abs(tile_units(env, t, WHEAT) - 3.0) < 1e-9     # nothing forecast


def test_a_one_shot_that_cannot_ripen_is_worth_nothing():
    env = mk()
    at(env, 22, 1)
    t = plant(env, MELON, day0=22, units=1)                # first yield day 32
    assert abs(tile_units(env, t, MELON)) < 1e-9


def test_recurring_crop_counts_only_its_production():
    env = mk()
    at(env, 8, 12)
    t = plant(env, TOMATO, day0=2, units=0)                # before its first production
    assert abs(tile_units(env, t, TOMATO)) < 1e-9
    env.yieldu[0, 0, t] = 2
    assert abs(tile_units(env, t, TOMATO) - 2.0) < 1e-9


def test_seeds_and_animals_in_the_shed_are_worth_nothing():
    env = mk()
    at(env, 5, 1)
    base = float(env._phi(melt=False)[0, 0])
    env.seeds[0, 0, TOMATO] += 3
    env.shed[0, 0, len(spec.PRODUCT_LIST) + COW] += 1
    assert abs(float(env._phi(melt=False)[0, 0]) - base) < 1e-9

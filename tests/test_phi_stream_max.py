"""The max-efficiency animal stream (phi_stream_max).

Every remaining delivery that fits, each at what a fully cared and fed
animal delivers; the next one at the best it can still reach from the live
bank. Read out in units: linear pricing (phi_liquid off), phi with the
stream on minus phi with it off, divided by the product price.
"""

import sys

sys.path.insert(0, ".")

from kfarm.rl import spec
from kfarm.rl.torch_env import TorchVecEnv, K_EMPTY, K_PASTURE, K_COOP

COW = spec.ANIMAL_LIST.index("COW")
GOOSE = spec.ANIMAL_LIST.index("GOOSE")
SHEEP = spec.ANIMAL_LIST.index("SHEEP")
PROD = {COW: "MILK", GOOSE: "EGG", SHEEP: "WOOL"}


def mk():
    env = TorchVecEnv(1, device="cpu", obs_mode="v2", market_mode="fast",
                      compile_unit=False, compile_obs=False, compile_step=False,
                      phi_liquid=False, phi_stream_beta=1.0, phi_stream_max=True,
                      phi_manure_beta=0.0)
    env.reset()
    return env


def put(env, animal, day, day0, bonus=0, held=0, consec=0):
    env._day_t.fill_(day)
    env._step_t.fill_(day * 24)
    t = int((env.kind[0, 0] == K_EMPTY).nonzero()[0])
    env.kind[0, 0, t] = K_COOP if animal == GOOSE else K_PASTURE
    env.animal[0, 0, t] = animal + 1
    env.day0[0, 0, t] = day0
    env.bonus[0, 0, t] = bonus
    env.yieldu[0, 0, t] = held
    env.consec[0, 0, t] = consec
    return t


def stream_units(env, animal):
    on = float(env._phi(melt=False)[0, 0])
    env.phi_stream_beta = 0.0
    off = float(env._phi(melt=False)[0, 0])
    env.phi_stream_beta = 1.0
    px = float(env.prices()[0, spec.PRODUCT_LIST.index(PROD[animal])])
    return (on - off) / px


def test_placement_counts_every_delivery_at_full_care():
    # cow placed day 2: first delivery at the end of day 9 (7 nights bank,
    # capped at 6), then 3 each (1 + 2 banked) on nights 11..27 -> 6 + 9*3.
    # The traced cow delivered exactly this: 33 milk.
    env = mk()
    put(env, COW, day=2, day0=2)
    assert abs(stream_units(env, COW) - 33.0) < 1e-6


def test_full_size_per_species():
    # mid-season, just after a delivery, fully banked so far: later
    # deliveries count min(cap, 1 + interval): goose 2, cow 3, sheep 4
    for animal, full in ((GOOSE, 2), (COW, 3), (SHEEP, 4)):
        a = mk()
        put(a, animal, day=15, day0=0, bonus=1)
        u = stream_units(a, animal)
        assert u > 0
        # one interval earlier, same phase and bank: exactly one more full
        # delivery ahead
        c = mk()
        put(c, animal, day=15 - int(c.a_int[animal]), day0=0, bonus=1)
        assert abs(stream_units(c, animal) - u - full) < 1e-6, (animal, u)


def test_missed_night_loses_exactly_one_unit():
    # cow mid-cycle, one night before the delivery night: bank 1 (cared)
    # vs 0 (missed) -> next delivery 3 vs 2, later ones unchanged
    kept, lost = mk(), mk()
    # day0=0, first=8 -> deliveries end of days 7, 9, 11, ...; day 10 is
    # one day before the delivery night of day 11
    put(kept, COW, day=10, day0=0, bonus=1)
    put(lost, COW, day=10, day0=0, bonus=0)
    assert abs(stream_units(kept, COW) - stream_units(lost, COW) - 1.0) < 1e-6


def test_cap_slack_absorbs_a_miss():
    # first cycle: 7 nights bank into a delivery capped at 6, so one missed
    # night early on costs nothing
    a, b = mk(), mk()
    put(a, COW, day=5, day0=2, bonus=3)
    put(b, COW, day=5, day0=2, bonus=2)
    assert abs(stream_units(a, COW) - stream_units(b, COW)) < 1e-6


def test_tile_stock_ignored():
    a, b = mk(), mk()
    put(a, COW, day=10, day0=0, bonus=1, held=0)
    put(b, COW, day=10, day0=0, bonus=1, held=5)
    assert abs(stream_units(a, COW) - stream_units(b, COW)) < 1e-6


def test_nothing_after_the_last_sellable_delivery():
    env = mk()
    put(env, COW, day=28, day0=0, bonus=1)
    assert abs(stream_units(env, COW)) < 1e-6

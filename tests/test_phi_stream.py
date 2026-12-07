"""Behavioral contract of the stream premium + tile discount in _phi.

Direct state pokes (no policy): assert the credit ladder's load-bearing
properties -- placement pays, neglect costs, time decays the premium,
tile goods are worth less than shed goods, and both knobs at defaults
reproduce the old phi exactly.
"""

import sys

import torch

sys.path.insert(0, ".")

from kfarm.rl import spec
from kfarm.rl.torch_env import TorchVecEnv, K_EMPTY, K_PASTURE

NP = len(spec.PRODUCT_LIST)
COW = spec.ANIMAL_LIST.index("COW")


def mk(**kw):
    env = TorchVecEnv(1, device="cpu", obs_mode="v2", market_mode="fast",
                      compile_unit=False, compile_obs=False,
                      compile_step=False, phi_liquid=True, **kw)
    env.reset()
    return env


def phi(env):
    return env._phi(melt=False)[0, 0].item()


def place_cow(env, tile, day0=0, fed=True):
    env.kind[0, 0, tile] = K_PASTURE
    env.animal[0, 0, tile] = COW + 1
    env.day0[0, 0, tile] = day0
    env.tended[0, 0, tile] = fed
    env.consec[0, 0, tile] = 0


def test_defaults_are_old_phi():
    a, b = mk(), mk(phi_stream_beta=0.0, phi_tile_discount=1.0)
    t = int((a.kind[0, 0] == K_EMPTY).nonzero()[0])
    for e in (a, b):
        place_cow(e, t)
        e.yieldu[0, 0, t] = 2
    assert abs(phi(a) - phi(b)) < 1e-6


def test_placement_pays_premium():
    base, stream = mk(), mk(phi_stream_beta=0.5)
    t = int((base.kind[0, 0] == K_EMPTY).nonzero()[0])
    p0b, p0s = phi(base), phi(stream)
    for e in (base, stream):
        place_cow(e, t)
    gain_base = phi(base) - p0b        # old phi: cost only
    gain_stream = phi(stream) - p0s    # new phi: cost + premium
    prem = gain_stream - gain_base
    # cow day 0, 30-day game: deliveries at day 8,10,...,28 = 11 events,
    # beta 0.5, milk price >= 100 on a fresh curve -> premium >= 400
    assert prem > 400, prem
    assert prem < 3000, prem           # sane magnitude


def test_unfed_strike_zeroes_premium():
    env = mk(phi_stream_beta=0.5)
    t = int((env.kind[0, 0] == K_EMPTY).nonzero()[0])
    place_cow(env, t)
    healthy = phi(env)
    env.consec[0, 0, t] = 1
    struck = phi(env)
    assert healthy - struck > 400, (healthy, struck)  # premium vaporized
    env.consec[0, 0, t] = 0
    assert abs(phi(env) - healthy) < 1e-6             # feeding restores it


def test_premium_decays_with_day():
    early, late = mk(phi_stream_beta=0.5), mk(phi_stream_beta=0.5)
    te = int((early.kind[0, 0] == K_EMPTY).nonzero()[0])
    place_cow(early, te, day0=0)
    tl = int((late.kind[0, 0] == K_EMPTY).nonzero()[0])
    place_cow(late, tl, day0=0)
    late._day_t.fill_(24)              # same cow, seen on day 24
    late.day0[0, 0, tl] = 24           # freshly placed day 24
    assert phi(early) - phi(late) > 300  # late placement worth much less


def test_tile_discount_orders_tile_below_shed():
    tile_e, shed_e = mk(phi_tile_discount=0.9), mk(phi_tile_discount=0.9)
    t = int((tile_e.kind[0, 0] == K_EMPTY).nonzero()[0])
    place_cow(tile_e, t)
    place_cow(shed_e, t)
    tile_e.yieldu[0, 0, t] = 4                      # 4 milk on the tile
    shed_e.shed[0, 0, spec.PRODUCT_LIST.index("MILK")] = 4  # 4 in the shed
    diff = phi(shed_e) - phi(tile_e)
    assert diff > 20, diff              # shed strictly safer = worth more
    # pickup (tile -> carried) closes exactly that gap
    tile_e.yieldu[0, 0, t] = 0
    tile_e.uinv[0, 0, 0, spec.PRODUCT_LIST.index("MILK")] = 4
    assert abs(phi(shed_e) - phi(tile_e)) < 1e-6


def test_fertilizing_alone_pays_nothing():
    """The old fert premium is GONE (2026-08-28). It credited any fertilized
    plant a flat per-window-day bonus, but fertiliser only does anything on a
    repeat-yielding crop -- `add = where(fert, 2, 1)` is inside `prod`, which
    requires `ongoing` -- so it paid for fertilising wheat, carrot and melon,
    where the engine does nothing at all. Its job is now the crop doubling
    (tests/test_phi_crop.py), which needs the tile watered AND fertilised AND
    on track, and applies only to tomato and strawberry."""
    from kfarm.rl.torch_env import K_PLANT
    for crop in ("STRAWBERRY", "MELON"):
        env = mk()
        t = int((env.kind[0, 0] == K_EMPTY).nonzero()[0])
        env.kind[0, 0, t] = K_PLANT
        env.crop[0, 0, t] = spec.CROP_LIST.index(crop)
        env.day0[0, 0, t] = 0
        p0 = phi(env)
        env.fert_until[0, 0, t] = int(env._day_t[0]) + 2   # FERTILIZE effect
        assert abs(phi(env) - p0) < 1e-9, crop


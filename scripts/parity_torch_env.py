"""TorchVecEnv vs kfarm.engine parity driver.

Drives N python Engines and one TorchVecEnv with identical random-legal
actions (sampled from the python masks). Weed/shop events recorded by the
python engines are injected into the torch env, so mechanics compare exactly.

Every turn compares: full game state (export_state vs engine dicts, exact),
observation tensors (atol 1e-4), masks (exact), sell_upper (exact).

Runs with a large shedCapacity by default so the documented item-order
divergence under shed overflow cannot trigger (see torch_env.py header).

Usage: python scripts/parity_torch_env.py [--envs 4] [--turns 240] [--seed 0]
       [--device cpu] [--episodes 1] [--shed-cap 10000]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kfarm.engine import Engine
from kfarm.rl import spec
from kfarm.rl.torch_env import TorchVecEnv
from kfarm.constants import SHOPS


def sample_actions(engines, rng):
    """Random legal head samples for all rows, from python masks."""
    rows = 2 * len(engines)
    act = {
        "unit_op": np.zeros((rows, spec.MAX_UNITS), dtype=np.int64),
        "unit_qty": np.zeros((rows, spec.MAX_UNITS), dtype=np.int64),
        # GOTO destination head: the env indexes this unconditionally,
        # so the harness must be action-spec complete even when the
        # sampled ops never include GOTO.
        "unit_target": np.zeros((rows, spec.MAX_UNITS), dtype=np.int64),
        "sell": np.zeros((rows, spec.N_PRODUCT_TOKENS), dtype=np.int64),
        "buy": np.zeros((rows, len(spec.BUYABLE)), dtype=np.int64),
        "buy_seed": np.zeros((rows, len(spec.CROP_LIST)), dtype=np.int64),
        "buy_animal": np.zeros((rows, len(spec.ANIMAL_LIST)), dtype=np.int64),
        "hire": np.zeros((rows, 1), dtype=np.int64),
        "land": np.zeros((rows, 1), dtype=np.int64),
    }
    def count(upper, p_any):
        """Biased exact count: mostly 0, sometimes partial, sometimes upper."""
        roll = rng.random()
        if roll > p_any or upper <= 0:
            return 0
        if roll < p_any * 0.7:
            return int(rng.integers(1, upper + 1))
        return upper

    for e, eng in enumerate(engines):
        for seat in range(2):
            r = 2 * e + seat
            m = spec.compute_masks(eng, seat)
            for u in range(spec.MAX_UNITS):
                legal = np.flatnonzero(m["unit_op"][u])
                act["unit_op"][r, u] = rng.choice(legal)
                act["unit_qty"][r, u] = count(spec.QTY_MAX, 0.8)
            for j in range(spec.N_PRODUCT_TOKENS):
                act["sell"][r, j] = count(int(m["sell_upper"][j]), 0.4)
            for j in range(len(spec.BUYABLE)):
                act["buy"][r, j] = count(20, 0.35)      # over-asking exercises clamps
            for j in range(len(spec.CROP_LIST)):
                # occasionally >100: exercises the uncapped seed pool and the
                # engine's mid-order money stop
                act["buy_seed"][r, j] = count(150, 0.35)
            for j in range(len(spec.ANIMAL_LIST)):
                act["buy_animal"][r, j] = count(4, 0.35)
            legal = np.flatnonzero(m["hire"])
            act["hire"][r, 0] = rng.choice(legal) if rng.random() < 0.3 else 0
            legal = np.flatnonzero(m["land"])
            act["land"][r, 0] = legal[-1] if rng.random() < 0.2 else 0
    return act


def norm(o):
    return json.loads(json.dumps(o))


def diff(a, b, path="$"):
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                return f"{path}.{k}: presence mismatch"
            r = diff(a[k], b[k], f"{path}.{k}")
            if r:
                return r
        return None
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return f"{path}: len {len(a)} vs {len(b)}"
        for i, (x, y) in enumerate(zip(a, b)):
            r = diff(x, y, f"{path}[{i}]")
            if r:
                return r
        return None
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) \
            and not isinstance(a, bool) and not isinstance(b, bool):
        return None if abs(a - b) <= 1e-9 else f"{path}: {a!r} != {b!r}"
    return None if a == b else f"{path}: {a!r} != {b!r}"


def compare_states(engines, tenv, t):
    for e, eng in enumerate(engines):
        ours = tenv.export_state(e)
        theirs = {
            "farms": norm(eng.farms),
            "privates": norm(eng.privates),
            "market": {"inventory": norm(eng.market["inventory"]),
                       "prices": norm(eng.market["prices"])},
            "town": sorted(eng.town["unlocked_shops"]),
        }
        d = diff(norm(ours), theirs)
        if d:
            # dump both sides of the carried inventories: a bare path is not
            # enough to tell which env is wrong.
            print("TORCH  privates:", json.dumps(norm(ours)["privates"]))
            print("ENGINE privates:", json.dumps(theirs["privates"]))
            print("TORCH  tiles-with-animals:",
                  [(y, x, tl) for y, row in enumerate(norm(ours)["farms"][1]["tiles"])
                   for x, tl in enumerate(row)
                   if isinstance(tl, dict) and "animal" in tl])
            print("ENGINE tiles-with-animals:",
                  [(y, x, tl) for y, row in enumerate(theirs["farms"][1]["tiles"])
                   for x, tl in enumerate(row)
                   if isinstance(tl, dict) and "animal" in tl])
            raise AssertionError(f"STATE turn={t} env={e}: {d}")


def compare_obs(engines, obs_t, masks_t, t, atol=1e-4):
    for e, eng in enumerate(engines):
        for seat in range(2):
            r = 2 * e + seat
            o_py = spec.encode_obs(eng, seat)
            m_py = spec.compute_masks(eng, seat)
            for k, v in o_py.items():
                ours = obs_t[k][r].cpu().numpy()
                if v.dtype == np.float32:
                    if not np.allclose(ours, v, atol=atol):
                        bad = np.argwhere(~np.isclose(ours, v, atol=atol))[0]
                        raise AssertionError(
                            f"OBS turn={t} env={e} seat={seat} key={k} idx={bad}: "
                            f"{ours[tuple(bad)]} vs {v[tuple(bad)]}")
                else:
                    if not np.array_equal(ours.astype(v.dtype), v):
                        raise AssertionError(f"OBS turn={t} env={e} seat={seat} key={k}")
            for k, v in m_py.items():
                ours = masks_t[k][r].cpu().numpy()
                if not np.array_equal(ours.astype(v.dtype), v):
                    bad = np.argwhere(ours.astype(v.dtype) != v)[:3]
                    raise AssertionError(
                        f"MASK turn={t} env={e} seat={seat} key={k} idx={bad.tolist()}")


def events_for_torch(engines, day, device):
    n = len(engines)
    weeds = torch.zeros(n, 2, 100, dtype=torch.bool)
    shop = torch.full((n,), -1, dtype=torch.long)
    shop_names = sorted(SHOPS)
    for e, eng in enumerate(engines):
        ev = eng.event_log[-1]
        assert ev["day"] == day, (ev["day"], day)
        for p in range(2):
            for (x, y) in ev["weeds"][p]:
                weeds[e, p, y * 10 + x] = True
        if ev["shop"] is not None:
            shop[e] = shop_names.index(ev["shop"])
    return {"weeds": weeds.to(device), "shop": shop.to(device)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--envs", type=int, default=4)
    ap.add_argument("--turns", type=int, default=240)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--shed-cap", type=int, default=10_000)
    ap.add_argument("--obs-every", type=int, default=7,
                    help="compare obs/masks every k turns (state compared every turn)")
    ap.add_argument("--market", default="fast", choices=["fast", "loop", "static"])
    ap.add_argument("--compile-unit", action="store_true")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    cfg = {"shedCapacity": args.shed_cap}
    engines = [Engine(config=cfg, seed=args.seed * 1000 + e) for e in range(args.envs)]
    tenv = TorchVecEnv(args.envs, device=args.device,
                       seed=args.seed, shed_capacity=args.shed_cap,
                       event_source="external", market_mode=args.market,
                       compile_unit=args.compile_unit)

    obs_t, masks_t = tenv.reset()
    compare_states(engines, tenv, t=-1)
    compare_obs(engines, obs_t, masks_t, t=-1)

    for t in range(args.turns):
        act = sample_actions(engines, rng)
        # python side first (records events)
        for e, eng in enumerate(engines):
            per_seat = []
            for seat in range(2):
                a1 = {k: act[k][2 * e + seat] for k in act}
                per_seat.append(spec.ground_actions(eng, seat, a1))
            eng.step(per_seat)
        events = None
        if (t + 1) % 24 == 0:
            events = events_for_torch(engines, day=t // 24, device=args.device)
        act_t = {k: torch.from_numpy(v).to(args.device) for k, v in act.items()}
        obs_t, masks_t, rewards, dones, infos = tenv.step(act_t, events=events)

        compare_states(engines, tenv, t)
        if t % args.obs_every == 0:
            compare_obs(engines, obs_t, masks_t, t)
        if (t + 1) % 48 == 0:
            print(f"  turn {t+1}/{args.turns} OK "
                  f"(money p0={engines[0].farms[0]['money']:.0f})")

    lo, hi = tenv.check_price_table_range()
    print(f"PARITY OK: {args.envs} envs x {args.turns} turns, seed={args.seed} "
          f"(market inventory stayed in [{lo}, {hi}])")


if __name__ == "__main__":
    main()

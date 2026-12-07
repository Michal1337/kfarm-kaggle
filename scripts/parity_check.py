"""Parity check: kfarm.engine vs the official kaggle-environments engine.

For each (matchup, seed): run the official env with deterministic agents,
then replay the recorded per-turn actions through kfarm.Engine and compare
the complete game state (farms, market, town, privates, day/hour) after
every turn. Any divergence prints the JSON path and both values.

Usage:  python scripts/parity_check.py [--seeds 11 42] [--fast]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kfarm.engine import Engine
from kfarm.agents import AGENTS


def normalize(o):
    return json.loads(json.dumps(o))


def diff(a, b, path=""):
    """Return the first difference path between two normalized JSON values."""
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a:
                return f"{path}.{k}: missing in ours (theirs={b[k]!r})"
            if k not in b:
                return f"{path}.{k}: missing in official (ours={a[k]!r})"
            d = diff(a[k], b[k], f"{path}.{k}")
            if d:
                return d
        return None
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return f"{path}: length {len(a)} vs {len(b)}"
        for i, (x, y) in enumerate(zip(a, b)):
            d = diff(x, y, f"{path}[{i}]")
            if d:
                return d
        return None
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool):
        if abs(a - b) > 1e-9:
            return f"{path}: {a!r} != {b!r}"
        return None
    if a != b:
        return f"{path}: {a!r} != {b!r}"
    return None


def compare_state(engine, official_step, t):
    """Compare engine state against one recorded official step (list of 2 agent states)."""
    o0 = normalize(official_step[0]["observation"])
    o1 = normalize(official_step[1]["observation"])
    ours = {
        "farms": normalize(engine.farms),
        "market": {"inventory": normalize(engine.market["inventory"]),
                   "prices": normalize(engine.market["prices"])},
        "town": normalize(engine.town),
        "day": engine.day,
        "hour": engine.hour,
        "private0": normalize(engine.privates[0]),
        "private1": normalize(engine.privates[1]),
    }
    theirs = {
        "farms": o0["farms"],
        "market": {"inventory": o0["market"]["inventory"],
                   "prices": o0["market"]["prices"]},
        "town": o0["town"],
        "day": o0["day"],
        "hour": o0["hour"],
        "private0": o0["private"],
        "private1": o1["private"],
    }
    d = diff(ours, theirs, "$")
    if d:
        raise AssertionError(f"turn {t}: {d}")


def run_matchup(name_a, name_b, seed, verbose=True):
    from kaggle_environments import make

    env = make("kaggriculture", configuration={"seed": seed})
    env.run([AGENTS[name_a], AGENTS[name_b]])
    steps = normalize([[dict(s) for s in step] for step in env.steps])
    assert env.info.get("seed") == seed, f"official env seed {env.info.get('seed')} != {seed}"

    engine = Engine(seed=seed)
    compare_state(engine, steps[0], t=-1)  # initial state

    for t in range(1, len(steps)):
        actions = [steps[t][0]["action"] or {}, steps[t][1]["action"] or {}]
        engine.step(actions)
        compare_state(engine, steps[t], t=t - 1)

    off_rewards = [steps[-1][i]["reward"] for i in range(2)]
    ours = engine.rewards
    assert all(abs(a - b) < 1e-9 for a, b in zip(ours, off_rewards)), \
        f"final rewards ours={ours} official={off_rewards}"
    if verbose:
        print(f"  PARITY OK  {name_a} vs {name_b}  seed={seed}  "
              f"turns={len(steps)-1}  rewards={off_rewards}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[11, 42])
    ap.add_argument("--fast", action="store_true", help="one seed, one matchup")
    args = ap.parse_args()

    matchups = [("starter", "starter"), ("exerciser", "exerciser"), ("starter", "exerciser")]
    seeds = args.seeds
    if args.fast:
        matchups, seeds = matchups[:1], seeds[:1]

    for name_a, name_b in matchups:
        for seed in seeds:
            run_matchup(name_a, name_b, seed)
    print("All parity checks passed.")


if __name__ == "__main__":
    main()

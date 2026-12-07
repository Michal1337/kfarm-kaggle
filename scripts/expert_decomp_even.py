"""Decompose TOP ladder episodes through OUR reward lens.

Phase 1: fast-scan all downloaded episode JSONs for final rewards (the
"rewards" key precedes "steps" in the dump layout, so reading the head
of each file suffices). Phase 2: for the top-K by best seat, hydrate
every step into the torch env (build_bc_dataset2.hydrate_full) and
compute our melted phi + money per day for the winning seat — the
day-by-day dense reward OUR function would have paid that expert.

Output: per-day d(phi) and d(money) curves + weekly sums, averaged over
the top-K winning seats. Compare against reward_decomp.py's output for
our own policy.

Usage: expert_decomp.py --episodes bc/ladder --top 5
"""

import argparse
import glob
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch

from build_bc_dataset2 import hydrate_full
from kfarm.rl.torch_env import TorchVecEnv

RE_R = re.compile(r'"rewards":\s*\[([0-9.eE+-]+),\s*([0-9.eE+-]+)\]')


def scan(files):
    out = []
    for f in files:
        with open(f, encoding="utf-8") as fh:
            head = fh.read(65536)
        m = RE_R.search(head)
        if m:
            lo = min(float(m.group(1)), float(m.group(2)))
            hi = max(float(m.group(1)), float(m.group(2)))
            if lo < 75000 or (hi - lo) > 15000:
                continue
            out.append((lo,
                        float(m.group(1)), float(m.group(2)), f))
    out.sort(reverse=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", default="bc/ladder")
    ap.add_argument("--top", type=int, default=6)
    args = ap.parse_args()
    files = glob.glob(f"{args.episodes}/**/*.json", recursive=True)
    ranked = scan(files)
    print(f"scanned {len(ranked)}/{len(files)} episodes")
    print("TOP 10:", [(round(r[0]), Path(r[3]).stem) for r in ranked[:10]])

    env = TorchVecEnv(1, device="cpu", obs_mode="v2", market_mode="fast",
                      compile_unit=False, compile_obs=False,
                      compile_step=False, phi_liquid=True,
                      phi_stream_beta=0.5, phi_tile_discount=0.9,
                      econ_melt_turns=720,
                      value_land=True)
    env.reset()
    D = 30
    dphi = [0.0] * D
    dmoney = [0.0] * D
    n = 0
    for best, r0, r1, f in ranked[: args.top]:
        seat = 0 if r0 >= r1 else 1
        d = json.load(open(f, encoding="utf-8"))
        steps = d["steps"]
        prev_phi = prev_money = None
        for t in range(len(steps)):
            o0 = steps[t][0]["observation"]
            o1 = steps[t][1]["observation"]
            hydrate_full(env, o0, o1, t)
            env._phi_prev = None if not hasattr(env, "_phi_prev") else env._phi_prev
            phi = float(env._phi(melt=True)[0, seat])
            money = float(env.money[0, seat])
            day = min(t // 24, D - 1)
            if prev_phi is not None:
                dphi[day] += phi - prev_phi
                dmoney[day] += money - prev_money
            prev_phi, prev_money = phi, money
        n += 1
        print(f"done {Path(f).stem} seat{seat} final={best:.0f}", flush=True)

    print(f"\nEVEN-SKILL AVERAGE over top-{n} winning seats (per-day, coins):")
    print("day     " + " ".join(f"{d:>6}" for d in range(0, 30, 3)))
    print("dphi    " + " ".join(f"{dphi[d] / n:6.0f}" for d in range(0, 30, 3)))
    print("dmoney  " + " ".join(f"{dmoney[d] / n:6.0f}" for d in range(0, 30, 3)))
    wk = lambda a, w: sum(a[w * 7:(w + 1) * 7]) / n
    print("week        0        1        2        3")
    print("dphi   " + " ".join(f"{wk(dphi, w):8.0f}" for w in range(4)))
    print("dmoney " + " ".join(f"{wk(dmoney, w):8.0f}" for w in range(4)))
    print("EVEN DECOMP DONE")


if __name__ == "__main__":
    main()

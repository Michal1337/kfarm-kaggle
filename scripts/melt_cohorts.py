"""Melt curve by PLAYER COHORT: top-3 / top-10 / top-25 / top-50.

Three players gave a noisy fit. This ranks every player in the corpus by
mean final money (min-episodes gated), hydrates episodes for the whole
top-50 ONCE, then re-fits the two-feature regression

    final_money - cash(d)  =  a + w_inv*INVENTORY(d) + w_cap*CAPITAL(d)

per day for each nested cohort, so cohort size trades noise against
"is this still elite play". Hydration is parallel; day boundaries only.

Usage: melt_cohorts.py --episodes bc/ladder [--min-eps 15] [--cap 900]
"""

import argparse
import glob
import json
import os
import re
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = str(Path(__file__).resolve().parents[1])
sys.path.insert(0, ROOT)
sys.path.insert(0, str(Path(__file__).resolve().parent))

RE_R = re.compile(r'"rewards":\s*\[([0-9.eE+-]+),\s*([0-9.eE+-]+)\]')
RE_T = re.compile(r'"TeamNames":\s*\[([^\]]*)\]')
D = 30
COHORTS = (3, 10, 25, 50)


def head_info(f):
    try:
        with open(f, encoding="utf-8") as fh:
            head = fh.read(65536)
    except Exception:
        return None
    m, t = RE_R.search(head), RE_T.search(head)
    if not m or not t:
        return None
    names = [n.strip().strip('"') for n in t.group(1).split('",')]
    if len(names) < 2:
        return None
    return names[:2], (float(m.group(1)), float(m.group(2)))


def rows_for(job):
    """Hydrate one episode's day boundaries -> rows for the ranked seat."""
    f, seat, rank, M = job
    os.chdir(ROOT)
    import torch  # noqa: F401
    from build_bc_dataset2 import hydrate_full
    from melt_calibrate import capital_value
    from kfarm.rl.torch_env import TorchVecEnv
    env = rows_for.env if hasattr(rows_for, "env") else None
    if env is None:
        env = TorchVecEnv(1, device="cpu", obs_mode="v2", market_mode="fast",
                          compile_unit=False, compile_obs=False,
                          compile_step=False, phi_liquid=True,
                          econ_melt_turns=720, value_land=True)
        env.reset()
        rows_for.env = env
    try:
        d = json.load(open(f, encoding="utf-8"))
    except Exception:
        return []
    steps = d["steps"]
    out = []
    for day in range(D):
        t = day * 24
        if t >= len(steps):
            break
        try:
            hydrate_full(env, steps[t][0]["observation"],
                         steps[t][1]["observation"], t)
            raw = float(env._phi(melt=False)[0, seat])
            money = float(env.money[0, seat])
            cap = capital_value(env, seat)
        except Exception:
            break
        A = raw - money
        if A <= 1.0:
            continue
        out.append((rank, day, A - cap, cap, M - money))
    return out


def fit(rows, days=D):
    """Per-day two-feature least squares. Returns {day: (w_inv, w_cap, n)}."""
    acc = defaultdict(lambda: [0.0] * 9)
    for _, day, inv, cap, y in rows:
        a = acc[day]
        a[0] += 1; a[1] += inv; a[2] += cap; a[3] += y
        a[4] += inv * inv; a[5] += cap * cap; a[6] += inv * cap
        a[7] += inv * y; a[8] += cap * y
    out = {}
    for day, (n, SI, SC, Sy, SII, SCC, SIC, SIy, SCy) in acc.items():
        if n < 25:
            continue
        cii = SII - SI * SI / n
        ccc = SCC - SC * SC / n
        cic = SIC - SI * SC / n
        ciy = SIy - SI * Sy / n
        ccy = SCy - SC * Sy / n
        det = cii * ccc - cic * cic
        if abs(det) < 1e-6:
            continue
        out[day] = ((ciy * ccc - ccy * cic) / det,
                    (ccy * cii - ciy * cic) / det, int(n))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", default="bc/ladder")
    ap.add_argument("--min-eps", type=int, default=15)
    ap.add_argument("--cap", type=int, default=900)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    files = sorted(glob.glob(f"{args.episodes}/**/*.json", recursive=True))
    print(f"scanning {len(files)} episodes for player stats", flush=True)
    stat = defaultdict(lambda: [0, 0.0, 0])          # n, sum money, wins
    meta = []
    for f in files:
        info = head_info(f)
        if not info:
            continue
        names, rew = info
        meta.append((f, names, rew))
        for s in (0, 1):
            st = stat[names[s]]
            st[0] += 1
            st[1] += rew[s]
            st[2] += int(rew[s] > rew[1 - s])
    board = sorted(((v[1] / v[0], v[2] / v[0], v[0], k)
                    for k, v in stat.items() if v[0] >= args.min_eps),
                   reverse=True)
    print(f"{len(stat)} players, {len(board)} with >= {args.min_eps} episodes\n")
    print("rank  mean_money   wr    eps  player")
    for i, (mm, wr, n, k) in enumerate(board[:50], 1):
        if i <= 12 or i % 10 == 0:
            print(f"{i:4d}  {mm:9.0f}  {wr:.2f}  {n:5d}  {k}")
    rank_of = {k: i for i, (_, _, _, k) in enumerate(board[:COHORTS[-1]], 1)}

    jobs = []
    for f, names, rew in meta:
        best = None
        for s in (0, 1):
            r = rank_of.get(names[s])
            if r and (best is None or r < best[1]):
                best = (s, r)
        if best:
            jobs.append((f, best[0], best[1], rew[best[0]]))
    jobs = jobs[: args.cap]
    print(f"\nhydrating {len(jobs)} episodes covering the top-"
          f"{COHORTS[-1]}", flush=True)

    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i, r in enumerate(ex.map(rows_for, jobs, chunksize=4)):
            rows += r
            if (i + 1) % 100 == 0:
                print(f"  {i + 1}/{len(jobs)}", flush=True)
    print(f"{len(rows)} day-rows\n", flush=True)

    fits = {c: fit([r for r in rows if r[0] <= c]) for c in COHORTS}
    print("CAPITAL  w_cap by cohort")
    print(" day " + "".join(f"   top{c:<3d}" for c in COHORTS) + "     n(top50)")
    for day in range(D):
        if not any(day in fits[c] for c in COHORTS):
            continue
        line = f" {day:3d} "
        for c in COHORTS:
            line += f"  {fits[c][day][1]:7.2f}" if day in fits[c] else "        -"
        line += f"   {fits[COHORTS[-1]].get(day, (0, 0, 0))[2]:6d}"
        print(line)
    print("\nINVENTORY  w_inv by cohort")
    print(" day " + "".join(f"   top{c:<3d}" for c in COHORTS))
    for day in range(D):
        if not any(day in fits[c] for c in COHORTS):
            continue
        line = f" {day:3d} "
        for c in COHORTS:
            line += f"  {fits[c][day][0]:7.2f}" if day in fits[c] else "        -"
        print(line)
    print("MELT COHORTS DONE", flush=True)


if __name__ == "__main__":
    main()

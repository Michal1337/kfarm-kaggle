"""Corpus statistics for BC selection: what do the ladder's end-states
look like, and how much data survives a given filter?

Per seat of every downloaded episode, extracts the FINAL farm: money,
quads, animals, hands, standing plants, win/loss. Then reports the
distributions and — the actionable part — how many seats survive
candidate filters (money bars x quads>=3 x animal bars), so the BC
selection can be chosen from data instead of guessed.

Parallel: one worker per episode file via a process pool.

Usage: ladder_stats.py --episodes bc/ladder [--workers 12]
"""

import argparse
import glob
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor


def scan_one(path):
    try:
        d = json.load(open(path, encoding="utf-8"))
    except Exception:
        return []
    rew = d.get("rewards") or [0, 0]
    obs = d["steps"][-1][0]["observation"]
    out = []
    for s, farm in enumerate(obs["farms"]):
        anim = plants = 0
        for row in farm["tiles"]:
            for t in row:
                if not isinstance(t, dict):
                    continue
                if t.get("animal"):
                    anim += 1
                elif t.get("kind") == "PLANT":
                    plants += 1
        out.append({
            "money": float(rew[s] or 0),
            "quads": len(farm.get("unlocked_quadrants", []) or ["NW"]),
            "anim": anim,
            "hands": len(farm.get("hands", [])),
            "plants": plants,
            "won": float(rew[s] or 0) > float(rew[1 - s] or 0),
        })
    return out


def pct(seats, key):
    v = sorted(x[key] for x in seats)
    if not v:
        return "-"
    q = lambda f: v[min(int(len(v) * f), len(v) - 1)]
    return f"p10={q(.1):.0f} p50={q(.5):.0f} p90={q(.9):.0f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", default="bc/ladder")
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    files = sorted(glob.glob(f"{args.episodes}/**/*.json", recursive=True))
    print(f"scanning {len(files)} episodes with {args.workers} workers",
          flush=True)
    seats = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i, res in enumerate(ex.map(scan_one, files, chunksize=4)):
            seats += res
            if (i + 1) % 200 == 0:
                print(f"  {i + 1}/{len(files)}", flush=True)
    n = len(seats)
    print(f"\n{n} seats ({n // 2} episodes)\n")

    print("MONEY   ", pct(seats, "money"))
    print("QUADS   ", pct(seats, "quads"), " histogram:",
          dict(sorted(Counter(x["quads"] for x in seats).items())))
    print("ANIMALS ", pct(seats, "anim"))
    print("HANDS   ", pct(seats, "hands"))
    print("PLANTS  ", pct(seats, "plants"))

    print("\nmoney by QUADS (mean / n):")
    for q in sorted(set(x["quads"] for x in seats)):
        g = [x for x in seats if x["quads"] == q]
        print(f"  quads={q}: {sum(x['money'] for x in g) / len(g):8.0f}"
              f"  n={len(g):5d}  anim_p50={sorted(x['anim'] for x in g)[len(g) // 2]}")

    print("\nmoney by ANIMALS bucket (mean / n):")
    for lo, hi in ((0, 0), (1, 5), (6, 10), (11, 15), (16, 20), (21, 99)):
        g = [x for x in seats if lo <= x["anim"] <= hi]
        if g:
            print(f"  anim {lo:2d}-{hi:2d}: {sum(x['money'] for x in g) / len(g):8.0f}"
                  f"  n={len(g):5d}  quads_p50="
                  f"{sorted(x['quads'] for x in g)[len(g) // 2]}")

    print("\nFILTER SURVIVAL (seats kept):")
    cands = [
        ("money>=60k (current)", lambda x: x["money"] >= 60000),
        ("money>=80k", lambda x: x["money"] >= 80000),
        ("money>=100k", lambda x: x["money"] >= 100000),
        ("quads>=3", lambda x: x["quads"] >= 3),
        ("anim>=10", lambda x: x["anim"] >= 10),
        ("60k + quads>=3", lambda x: x["money"] >= 60000 and x["quads"] >= 3),
        ("80k + quads>=3", lambda x: x["money"] >= 80000 and x["quads"] >= 3),
        ("80k + quads>=3 + anim>=10",
         lambda x: x["money"] >= 80000 and x["quads"] >= 3 and x["anim"] >= 10),
        ("100k + quads>=3 + anim>=10",
         lambda x: x["money"] >= 100000 and x["quads"] >= 3 and x["anim"] >= 10),
        ("won + 80k + quads>=3",
         lambda x: x["won"] and x["money"] >= 80000 and x["quads"] >= 3),
    ]
    for name, f in cands:
        g = [x for x in seats if f(x)]
        if g:
            print(f"  {name:28} {len(g):5d} seats ({len(g) / n:5.1%})  "
                  f"money_mean={sum(x['money'] for x in g) / len(g):7.0f}"
                  f"  anim_p50={sorted(x['anim'] for x in g)[len(g) // 2]:3d}"
                  f"  quads_p50={sorted(x['quads'] for x in g)[len(g) // 2]}")
        else:
            print(f"  {name:28} 0 seats")
    print("LADDER STATS DONE")


if __name__ == "__main__":
    main()

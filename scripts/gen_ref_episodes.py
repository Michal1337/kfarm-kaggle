"""Generate reference-agent episodes on the official engine for BC training.

Runs matchups among the Kaggriculture reference agents (MIT, tiers 0-5;
tiers 6-9 meta line per dataset NOTICE), records every step's per-seat
observation + submitted action + reward, and pickles one file per game.

Usage:
  python scripts/gen_ref_episodes.py --agents-dir <dir> --out <dir>
      [--workers 6] [--seeds 12] [--pairs meta]
"""
import argparse
import itertools
import os
import pickle
import sys
import time
from multiprocessing import Pool

TIER_AGENTS = {
    "hana": "homestead_hana.py",
    "mateo": "melon_mateo.py",
    "rita": "rancher_rita.py",
    "bea": "broker_bea.py",
    "lena": "ledger_lena.py",
    "silas": "slotter_silas.py",
    "cleo": "closer_cleo.py",
}
PAIR_SETS = {
    # the teachers that matter: animal economy + meta line
    "meta": ["rita", "bea", "lena", "silas", "cleo"],
    "full": list(TIER_AGENTS),
}


def run_game(job):
    agents_dir, out_dir, a, b, seed = job
    t0 = time.time()
    from kaggle_environments import make
    env = make("kaggriculture", configuration={"seed": seed})
    pa = os.path.join(agents_dir, TIER_AGENTS[a])
    pb = os.path.join(agents_dir, TIER_AGENTS[b])
    try:
        env.run([pa, pb])
    except Exception as e:  # noqa: BLE001 - record and move on
        return f"FAIL {a}v{b} s{seed}: {e}"
    steps = []
    for t, frame in enumerate(env.steps):
        rec = []
        for p in (0, 1):
            fp = frame[p]
            rec.append({
                "obs": fp.get("observation"),
                "action": fp.get("action"),
                "reward": fp.get("reward"),
                "status": fp.get("status"),
            })
        steps.append(rec)
    out = os.path.join(out_dir, f"{a}_vs_{b}_s{seed}.pkl")
    with open(out, "wb") as f:
        pickle.dump({"a": a, "b": b, "seed": seed, "steps": steps,
                     "final": [frame["reward"] for frame in env.steps[-1]]}, f,
                    protocol=4)
    fin = env.steps[-1]
    return (f"OK {a}v{b} s{seed} money=({fin[0]['reward']:.0f},"
            f"{fin[1]['reward']:.0f}) {time.time()-t0:.0f}s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agents-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seeds", type=int, default=12)
    ap.add_argument("--pairs", default="meta", choices=list(PAIR_SETS))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    names = PAIR_SETS[args.pairs]
    pairs = list(itertools.combinations(names, 2)) + [(n, n) for n in names]
    jobs = [(args.agents_dir, args.out, a, b, 1000 + s)
            for a, b in pairs for s in range(args.seeds)
            if not os.path.exists(os.path.join(
                args.out, f"{a}_vs_{b}_s{1000+s}.pkl"))]
    print(f"{len(jobs)} games to run on {args.workers} workers", flush=True)
    with Pool(args.workers) as pool:
        for i, msg in enumerate(pool.imap_unordered(run_game, jobs)):
            print(f"[{i+1}/{len(jobs)}] {msg}", flush=True)
    print("GEN DONE", flush=True)


if __name__ == "__main__":
    main()

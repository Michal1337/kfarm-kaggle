"""Evaluate a checkpoint against the reference-agent ladder on the
official engine. Reuses the deploy loader (main.py + KFARM_WEIGHTS).

Usage: bc_gauntlet.py --package <dir with main.py+kfarm+weights.pt>
                      --agents-dir <refagents dir> [--seeds 3]
                      [--tiers starter,rosa,hana,mateo,rita,cleo]
"""
import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor

TIER_FILES = {
    "finn": "fallow_finn.py", "walter": "wheat_walter.py",
    "rosa": "rotation_rosa.py", "hana": "homestead_hana.py",
    "mateo": "melon_mateo.py", "rita": "rancher_rita.py",
    "bea": "broker_bea.py", "lena": "ledger_lena.py",
    "silas": "slotter_silas.py", "cleo": "closer_cleo.py",
}


def run_game(job):
    """One official-engine game in a worker process."""
    pkg, agents_dir, tier, seed, seat, threads = job
    os.chdir(pkg)
    sys.path.insert(0, pkg)
    os.environ["KFARM_WEIGHTS"] = os.path.join(pkg, "weights.pt")
    import torch
    orig = torch.set_num_threads
    # the deploy agent grabs os.cpu_count() threads at init; with N workers
    # on one node that thrashes — cap every later call to the worker share
    torch.set_num_threads = lambda n: orig(threads)
    orig(threads)
    from kaggle_environments import make
    opp = ("starter" if tier == "starter"
           else os.path.join(agents_dir, TIER_FILES[tier]))
    env = make("kaggriculture", configuration={"seed": 2000 + seed})
    agents = ["main.py", opp] if seat == 0 else [opp, "main.py"]
    env.run(agents)
    r = [st.reward for st in env.steps[-1]]
    return tier, float(r[seat] or 0), float(r[1 - seat] or 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--package", required=True)
    ap.add_argument("--agents-dir", required=True)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--tiers", default="starter,rosa,hana,mateo,rita,cleo")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()

    pkg = os.path.abspath(args.package)
    tiers = args.tiers.split(",")
    jobs = [(pkg, os.path.abspath(args.agents_dir), tier, s, seat,
             args.threads)
            for tier in tiers for s in range(args.seeds) for seat in (0, 1)]
    res = {t: [] for t in tiers}
    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for tier, mine, other in ex.map(run_game, jobs):
                res[tier].append((mine, other))
    else:
        for job in jobs:
            tier, mine, other = run_game(job)
            res[tier].append((mine, other))
    for tier in tiers:
        rr = res[tier]
        n = len(rr)
        wins = sum(m > o for m, o in rr)
        print(f"{tier:8} wr={wins/n:.2f}  "
              f"our_money={sum(m for m, _ in rr)/n:8.0f}  "
              f"opp={sum(o for _, o in rr)/n:8.0f}", flush=True)
    print("GAUNTLET DONE", flush=True)


if __name__ == "__main__":
    main()

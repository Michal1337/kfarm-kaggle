"""Head-to-head between two checkpoints on the OFFICIAL engine.

The deploy module keeps model/env in module globals and reads a single
KFARM_WEIGHTS env var, so two file-path agents in one process would
share weights. Here each side is loaded as an INDEPENDENT module
instance (importlib under a distinct name) and initialized explicitly
with its own checkpoint, then both are passed to the engine as plain
callables. Seats alternate; each game is one worker process.

Usage: h2h.py --a runs/h64_export.pt --b runs/lopromo_export.pt
              [--seeds 5] [--workers 10] [--label-a h64 --label-b lopromo]
"""

import argparse
import importlib.util
import os
import sys
from concurrent.futures import ProcessPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load_side(weights, name, threads):
    import torch
    orig = torch.set_num_threads
    torch.set_num_threads = lambda n: orig(threads)
    orig(threads)
    path = os.path.join(ROOT, "kfarm", "deploy", "kaggle_agent.py")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    mod._init(weights)
    return mod


def run_game(job):
    a_w, b_w, seed, a_seat, threads = job
    os.chdir(ROOT)
    sys.path.insert(0, ROOT)
    os.environ.setdefault("KFARM_DETERMINISTIC", "1")
    a = _load_side(a_w, "kfarm_side_a", threads)
    b = _load_side(b_w, "kfarm_side_b", threads)
    from kaggle_environments import make
    env = make("kaggriculture", configuration={"seed": 3000 + seed})
    agents = [a.agent, b.agent] if a_seat == 0 else [b.agent, a.agent]
    env.run(agents)
    r = [st.reward for st in env.steps[-1]]
    a_money = float(r[a_seat] or 0)
    b_money = float(r[1 - a_seat] or 0)
    return a_money, b_money


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--label-a", default="A")
    ap.add_argument("--label-b", default="B")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()
    a_w = os.path.abspath(args.a)
    b_w = os.path.abspath(args.b)
    jobs = [(a_w, b_w, s, seat, args.threads)
            for s in range(args.seeds) for seat in (0, 1)]
    print(f"{args.label_a} vs {args.label_b}: {len(jobs)} games "
          f"({args.seeds} seeds x 2 seat arrangements), deterministic",
          flush=True)
    res = []
    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            res = list(ex.map(run_game, jobs))
    else:
        res = [run_game(j) for j in jobs]
    n = len(res)
    a_wins = sum(1 for am, bm in res if am > bm)
    ties = sum(1 for am, bm in res if am == bm)
    am = sum(x[0] for x in res) / n
    bm = sum(x[1] for x in res) / n
    print(f"\n{args.label_a:12} wins {a_wins}/{n}  (ties {ties})  "
          f"mean money {am:9.0f}")
    print(f"{args.label_b:12} wins {n - a_wins - ties}/{n}          "
          f"mean money {bm:9.0f}")
    print("per game (A money / B money):")
    for i, (x, y) in enumerate(res):
        print(f"  seed{i // 2} seat{i % 2}: {x:8.0f} / {y:8.0f}"
              f"  -> {args.label_a if x > y else args.label_b}")
    print("H2H DONE", flush=True)


if __name__ == "__main__":
    main()

"""Benchmark kfarm.Engine throughput (and optionally the official env).

Reports turns/sec (1 turn = both players act once) and per-agent SPS (2x).

Usage:  python scripts/bench_env.py [--episodes 20] [--official]
"""

import argparse
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kfarm.engine import Engine
from kfarm.agents import AGENTS


def bench_engine(agent_a, agent_b, episodes, seed0=1000):
    times, turns = [], 0
    for ep in range(episodes):
        engine = Engine(seed=seed0 + ep)
        t0 = time.perf_counter()
        engine.run([AGENTS[agent_a], AGENTS[agent_b]])
        times.append(time.perf_counter() - t0)
        turns += engine.t
    total = sum(times)
    tps = turns / total
    print(f"kfarm   {agent_a:>9} vs {agent_b:<9} : {episodes} eps in {total:6.2f}s  "
          f"| {statistics.mean(times)*1000:7.1f} ms/ep | {tps:8.0f} turns/s | {2*tps:8.0f} agent-SPS")
    return tps


def bench_official(agent_a, agent_b, episodes=2):
    from kaggle_environments import make
    times = []
    for ep in range(episodes):
        env = make("kaggriculture", configuration={"seed": 2000 + ep})
        t0 = time.perf_counter()
        env.run([AGENTS[agent_a], AGENTS[agent_b]])
        times.append(time.perf_counter() - t0)
    turns = episodes * 719
    total = sum(times)
    tps = turns / total
    print(f"official {agent_a:>8} vs {agent_b:<9} : {episodes} eps in {total:6.2f}s  "
          f"| {statistics.mean(times)*1000:7.1f} ms/ep | {tps:8.0f} turns/s | {2*tps:8.0f} agent-SPS")
    return tps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--official", action="store_true", help="also time the official env (slow)")
    args = ap.parse_args()

    fast = bench_engine("starter", "starter", args.episodes)
    bench_engine("exerciser", "exerciser", args.episodes)
    if args.official:
        slow = bench_official("starter", "starter")
        print(f"speedup vs official framework: {fast/slow:.0f}x")


if __name__ == "__main__":
    main()

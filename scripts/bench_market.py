"""Market-path benchmark: loop vs fast (closed-form hybrid), plus parity.

Two workloads:
  starter — realistic light market traffic (1-unit sells, occasional buys)
  dump    — stress: every 8 turns both seats dump full stock + buy 16 wheat
            (exercises big sells, floor crossings, money aborts)

Usage: python scripts/bench_market.py [--n-envs 1024 4096] [--turns 200]
"""

import argparse
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from kfarm.rl import spec
from kfarm.rl.scripted_torch import torch_starter
from kfarm.rl.torch_env import TorchVecEnv, NP


def dump_actions(env, t):
    act = torch_starter(env)
    if t % 8 == 0:
        stock = env.shed[:, :, :NP].reshape(env.rows, NP)
        act["sell"] = stock.clone()                       # dump everything
        act["buy"][:, 0] = 5                              # 16 wheat
    return act


def bench(device, n_envs, turns, workload):
    out = {}
    # (name, market_mode, compile_unit, compile_obs, static_buffers, graph)
    variants = [
        ("loop", "loop", False, False, False, False),
        ("fast", "fast", False, False, False, False),
        ("fast+cu", "fast", True, False, False, False),
        ("fast+cu+co", "fast", True, True, False, False),
        ("static+all", "static", True, True, True, False),
        ("static+graph", "static", False, False, True, True),
    ]
    for name, mode, cu, co, sb, graph in variants:
        env = TorchVecEnv(n_envs, device=device, seed=7, obs_mode="joint",
                          market_mode=mode, compile_unit=cu, compile_obs=co,
                          static_buffers=sb, env_graphs=graph)
        env.reset()
        actor = (lambda e, t: torch_starter(e)) if workload == "starter" else dump_actions
        warm = 40 if (cu or co) else 20               # compile warmup
        try:
            if graph:
                env.capture_step_graphs()
            for t in range(warm):
                env.step(actor(env, t))
            run = lambda t: env.step(actor(env, t))
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for t in range(turns):
                run(t)
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
        except Exception as e:
            print(f"  N={n_envs:<5} {workload:<7} {name:<13}: FAILED "
                  f"({type(e).__name__}: {str(e)[:80]})")
            continue
        out[name] = dt / turns * 1000
        print(f"  N={n_envs:<5} {workload:<7} {name:<13}: {out[name]:7.1f} ms/turn  "
              f"({n_envs * 2 * turns / dt:9.0f} agent-transitions/s)")
    base = out.get("loop")
    if base:
        gains = "  ".join(f"{k}={base / v:.2f}x" for k, v in out.items() if k != "loop")
        print(f"  N={n_envs:<5} {workload:<7} vs loop: {gains}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-envs", type=int, nargs="*", default=[1024, 4096])
    ap.add_argument("--turns", type=int, default=200)
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={device} gpu="
          f"{torch.cuda.get_device_name(0) if device == 'cuda' else '-'}")
    for n in args.n_envs:
        for workload in ("starter", "dump"):
            bench(device, n, args.turns, workload)


if __name__ == "__main__":
    main()

"""Isolate collect-loop stages: env.step vs net.act vs obs encode.

Times each stage separately over real collect turns to localize a
throughput regression. Usage: python scripts/bench_act.py [--n-envs 2048]
"""

import argparse
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from kfarm.rl.net import ModelConfig
from kfarm.rl.net import KfarmJointNet
from kfarm.rl.torch_env import TorchVecEnv


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-envs", type=int, default=2048)
    ap.add_argument("--turns", type=int, default=24)
    ap.add_argument("--board-grid", type=int, default=10)
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--market", default="fast", choices=["fast", "loop", "static"])
    ap.add_argument("--compile-step", action="store_true")
    ap.add_argument("--env-graphs", action="store_true")
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"dev={dev} N={args.n_envs} grid={args.board_grid} bf16={args.bf16} "
          f"market={args.market} compile_step={args.compile_step} "
          f"graphs={args.env_graphs}")

    env = TorchVecEnv(args.n_envs, device=dev, obs_mode="joint", reward_mode="margin_econ",
                      market_mode=args.market, compile_step=args.compile_step,
                      compile_obs=args.compile_step, env_graphs=args.env_graphs)
    if env.env_graphs:
        env.capture_step_graphs()
    net = KfarmJointNet(ModelConfig(arch="joint", embed_dim=128, depth=4,
                                    n_heads=8, board_grid=args.board_grid)).to(dev)
    net.eval()
    obs, masks = env.reset()
    rows = env.rows

    ac = torch.autocast(dev, dtype=torch.bfloat16) if args.bf16 else None

    # warmup
    for _ in range(3):
        with torch.no_grad():
            if ac:
                with ac:
                    out = net.act(obs, masks)
            else:
                out = net.act(obs, masks)
        obs, masks, _, _, _ = env.step(out.actions)
    sync()

    t_act = t_env = 0.0
    # per-head timing of one _distributions call, trunk vs heads
    for _ in range(args.turns):
        t0 = time.perf_counter()
        with torch.no_grad():
            if ac:
                with ac:
                    out = net.act(obs, masks)
            else:
                out = net.act(obs, masks)
        sync()
        t1 = time.perf_counter()
        obs, masks, _, _, _ = env.step(out.actions)
        sync()
        t2 = time.perf_counter()
        t_act += t1 - t0
        t_env += t2 - t1
    n = args.turns
    steps = n * rows
    print(f"act  : {t_act/n*1000:8.1f} ms/turn  ({steps/t_act:8.0f} SPS)")
    print(f"env  : {t_env/n*1000:8.1f} ms/turn  ({steps/t_env:8.0f} SPS)")
    print(f"TOTAL: {(t_act+t_env)/n*1000:8.1f} ms/turn  ({steps/(t_act+t_env):8.0f} SPS)")

    # break act() down further: trunk vs distributions vs sampling
    with torch.no_grad():
        sync(); t0 = time.perf_counter()
        for _ in range(8):
            hid = net._trunk(obs)
        sync(); t1 = time.perf_counter()
        for _ in range(8):
            logp, v, m = net._distributions(obs, masks)
        sync(); t2 = time.perf_counter()
        for _ in range(8):
            out = net.act(obs, masks)
        sync(); t3 = time.perf_counter()
    print(f"trunk only     : {(t1-t0)/8*1000:8.1f} ms")
    print(f"+ distributions: {(t2-t1)/8*1000:8.1f} ms")
    print(f"+ sample/logp  : {(t3-t2)/8*1000:8.1f} ms")


if __name__ == "__main__":
    main()

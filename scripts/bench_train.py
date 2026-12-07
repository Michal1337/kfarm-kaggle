"""Component-level training throughput benchmark.

Measures, in isolation and end-to-end:
  1. engine        : raw game turns/s (starter agents)
  2. encode        : encode_obs + compute_masks per observation
  3. forward       : model.act() batched forward, several batch sizes
  4. collect(serial): full rollout collection SPS (env+encode+forward)
  5. collect(subproc): same with worker sharding
  6. update        : PPO update phase SPS-equivalent

Usage: python scripts/bench_train.py [--device auto] [--workers 8] [--n-envs 32]
"""

import argparse
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kfarm.agents import AGENTS
from kfarm.engine import Engine
from kfarm.rl import spec
from kfarm.rl.config import TrainConfig, EnvConfig, PPOTrainConfig
from kfarm.rl.net import KfarmNet, ModelConfig
from kfarm.rl.ppo import PPOTrainer, obs_to_torch, masks_to_torch, resolve_device


def bench_engine(episodes=5):
    t0 = time.perf_counter()
    turns = 0
    for ep in range(episodes):
        eng = Engine(seed=100 + ep)
        eng.run([AGENTS["starter"], AGENTS["starter"]])
        turns += eng.t
    dt = time.perf_counter() - t0
    return turns / dt


def bench_encode(n=300):
    eng = Engine(seed=1)
    for _ in range(100):   # mid-game state
        obs = eng.observe_all()
        eng.step([AGENTS["exerciser"](obs[0]), AGENTS["exerciser"](obs[1])])
    t0 = time.perf_counter()
    for i in range(n):
        spec.encode_obs(eng, i % 2)
        spec.compute_masks(eng, i % 2)
    dt = time.perf_counter() - t0
    return n / dt, dt / n * 1000


def _batch(engines, device):
    obs_list = [spec.encode_obs(e, s) for e in engines for s in range(2)]
    m_list = [spec.compute_masks(e, s) for e in engines for s in range(2)]
    obs = {k: np.stack([o[k] for o in obs_list]) for k in obs_list[0]}
    masks = {k: np.stack([m[k] for m in m_list]) for k in m_list[0]}
    return obs_to_torch(obs, device), masks_to_torch(masks, device)


def bench_forward(device, batch_rows=(64, 256, 1024), iters=30):
    net = KfarmNet(ModelConfig()).to(device).eval()
    eng = Engine(seed=3)
    results = {}
    for rows in batch_rows:
        engines = [Engine(seed=10 + i) for i in range(max(1, rows // 2))]
        obs, masks = _batch(engines[:rows // 2], device)
        with torch.no_grad():
            net.act(obs, masks)                       # warmup
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(iters):
                net.act(obs, masks)
            if device.type == "cuda":
                torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        results[rows] = rows * iters / dt
    return results


def bench_collect(device, n_envs, workers, horizon=32, backend="python",
                  minibatch=4096, bf16=False, compile_model=False):
    cfg = TrainConfig(
        run_name="_bench", device=str(device),
        env=EnvConfig(backend=backend, n_envs=n_envs, n_workers=workers, seed0=42),
        model=ModelConfig(),
        ppo=PPOTrainConfig(total_updates=1, horizon=horizon, minibatch_size=minibatch,
                           bf16=bf16, compile=compile_model, warmup_updates=1,
                           eval_every=10**9, checkpoint_every=10**9),
    )
    tr = PPOTrainer(cfg)
    lv = tr.collect_rollout()                         # warmup (includes env reset)
    tr.update(lv)                                     # warmup update (CUDA init/autotune)
    t0 = time.perf_counter()
    last_values = tr.collect_rollout()
    t_collect = time.perf_counter() - t0
    t0 = time.perf_counter()
    tr.update(last_values)
    t_update = time.perf_counter() - t0
    rows = tr.rows
    if workers:
        tr.env.close()
    return rows * horizon / t_collect, rows * horizon / t_update, t_collect, t_update


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="auto")
    ap.add_argument("--n-envs", type=int, default=32)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--torch-envs", type=int, nargs="*", default=[256, 1024, 2048])
    ap.add_argument("--torch-minibatch", type=int, default=4096)
    ap.add_argument("--update-sweep", action="store_true",
                    help="focused update-phase sweep (minibatch x compile)")
    args = ap.parse_args()
    device = resolve_device(args.device)
    print(f"device={device}  torch={torch.__version__}  "
          f"gpu={torch.cuda.get_device_name(0) if device.type == 'cuda' else '-'}")

    tps = bench_engine()
    print(f"[1] engine only          : {tps:9.0f} turns/s ({2*tps:.0f} agent-SPS)")

    eps, ms = bench_encode()
    print(f"[2] encode+masks         : {eps:9.0f} obs/s   ({ms:.2f} ms/obs)")

    fwd = bench_forward(device)
    for rows, sps in fwd.items():
        print(f"[3] forward B={rows:<5}      : {sps:9.0f} obs/s")

    c_sps, u_sps, tc, tu = bench_collect(device, args.n_envs, 0)
    print(f"[4] collect serial       : {c_sps:9.0f} agent-SPS  (collect {tc:.1f}s, update {tu:.1f}s -> {u_sps:.0f} SPS-eq)")

    if args.workers > 0:
        while args.n_envs % args.workers:
            args.workers -= 1                          # nearest divisor of n_envs
        c_sps, u_sps, tc, tu = bench_collect(device, args.n_envs, args.workers)
        print(f"[5] collect {args.workers:>2} workers   : {c_sps:9.0f} agent-SPS  (collect {tc:.1f}s, update {tu:.1f}s)")

    if args.update_sweep:
        combos = [(4096, 4096, False), (4096, 8192, False), (4096, 8192, True),
                  (4096, 16384, True), (8192, 8192, True)]
        for n, mb, comp in combos:
            try:
                c_sps, u_sps, tc, tu = bench_collect(
                    device, n, 0, backend="torch", minibatch=mb, bf16=True,
                    compile_model=comp)
                tag = "compile" if comp else "eager  "
                e2e = 2 * n * 32 / (tc + tu)
                print(f"[7] N={n:<5} mb={mb:<6}{tag}: {c_sps:8.0f} SPS collect "
                      f"| update {tu:6.2f}s | end-to-end {e2e:8.0f} SPS")
            except torch.cuda.OutOfMemoryError:
                print(f"[7] N={n} mb={mb} OOM")
                torch.cuda.empty_cache()
    else:
        for n in args.torch_envs:
            for bf16 in (False, True):
                try:
                    c_sps, u_sps, tc, tu = bench_collect(
                        device, n, 0, backend="torch",
                        minibatch=args.torch_minibatch, bf16=bf16)
                    tag = "bf16" if bf16 else "fp32"
                    e2e = 2 * n * 32 / (tc + tu)
                    print(f"[6] torch-env N={n:<5}{tag} : {c_sps:9.0f} agent-SPS collect "
                          f"| update {tu:.2f}s | end-to-end {e2e:9.0f} SPS")
                except torch.cuda.OutOfMemoryError:
                    print(f"[6] torch-env N={n} OOM")
                    torch.cuda.empty_cache()

    print("done")


if __name__ == "__main__":
    main()

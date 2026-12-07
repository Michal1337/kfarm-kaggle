"""End-to-end training throughput: collect / update / total SPS.

Measures the real PPO loop (joint arch) across env sizes and model sizes,
with the env optimizations enabled. Reports the collect/update split so the
bottleneck is visible.

Usage: python scripts/bench_full.py [--n-envs 1024 2048 4096] [--models 1.2M 22M]
"""

import argparse
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from kfarm.rl.config import TrainConfig, EnvConfig, PPOTrainConfig
from kfarm.rl.net import ModelConfig
from kfarm.rl.ppo import PPOTrainer

MODELS = {
    "1.2M": dict(embed_dim=128, depth=4, n_heads=8),
    "5M":   dict(embed_dim=256, depth=6, n_heads=8),
    "22M":  dict(embed_dim=384, depth=10, n_heads=8),
    # ~100M: 400MB fp32 -> needs int8 to fit Kaggle's 100MB submission cap
    "100M": dict(embed_dim=768, depth=14, n_heads=12),
    "50M":  dict(embed_dim=640, depth=10, n_heads=10),
}
# activation memory scales with depth*width: a 22M minibatch of 4096 OOMs on
# anything below ~80GB (matches configs/a100_20m.yaml using 1024)
MINIBATCH = {"1.2M": 4096, "5M": 2048, "22M": 1024, "50M": 512, "100M": 512}


def run(n_envs, model_name, horizon, minibatch, iters, compile_model, board_grid=5,
        market="fast"):
    cfg = TrainConfig(
        run_name="_benchfull", device="auto",
        env=EnvConfig(backend="torch", n_envs=n_envs, reward_mode="margin_econ", seed0=3,
                      market_mode=market, compile_step=(market == "static")),
        model=ModelConfig(arch="joint", board_grid=board_grid, **MODELS[model_name]),
        ppo=PPOTrainConfig(total_updates=1, horizon=horizon, minibatch_size=minibatch,
                           bf16=True, compile=compile_model, collect_graphs=compile_model,
                           # throughput bench: no KL early-exit — update SPS must
                           # mean "full pass", not "however far the gate let it run"
                           target_kl=None,
                           warmup_updates=1, eval_every=10**9, checkpoint_every=10**9),
    )
    tr = PPOTrainer(cfg)
    n_params = sum(p.numel() for p in tr.model.parameters())
    tokens = tr.model.t_joint if hasattr(tr.model, "t_joint") else "-"
    lv = tr.collect_rollout()            # warmup (compile happens here)
    tr.update(lv)
    torch.cuda.synchronize()
    t_c = t_u = 0.0
    for _ in range(iters):
        t0 = time.perf_counter()
        lv = tr.collect_rollout()
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        tr.update(lv)
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        t_c += t1 - t0
        t_u += t2 - t1
    steps = iters * tr.rows * horizon
    tot = t_c + t_u
    print(f"  N={n_envs:<5} {model_name:<5} ({n_params/1e6:4.1f}M) grid={board_grid} "
          f"T={tokens} mb={minibatch} compile={int(compile_model)} | "
          f"collect {steps/t_c:8.0f} SPS  update {steps/t_u:8.0f} SPS  "
          f"| TOTAL {steps/tot:8.0f} SPS  ({t_c/iters:.2f}s + {t_u/iters:.2f}s)")
    del tr
    torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-envs", type=int, nargs="*", default=[1024, 2048, 4096])
    ap.add_argument("--models", nargs="*", default=["1.2M", "22M"])
    ap.add_argument("--horizon", type=int, default=32)
    ap.add_argument("--minibatch", type=int, default=0,
                    help="0 = per-model default (see MINIBATCH)")
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--grids", type=int, nargs="*", default=[5],
                    help="board_grid values to sweep (10 = per-tile tokens)")
    ap.add_argument("--market", default="fast", choices=["fast", "loop", "static"])
    args = ap.parse_args()
    print(f"gpu={torch.cuda.get_device_name(0)} torch={torch.__version__}")
    for m in args.models:
        for n in args.n_envs:
            for grid in args.grids:
                for comp in ([False, True] if args.compile else [False]):
                    mb = args.minibatch or MINIBATCH.get(m, 4096)
                    try:
                        run(n, m, args.horizon, mb, args.iters, comp, grid,
                            args.market)
                    except torch.cuda.OutOfMemoryError:
                        print(f"  N={n:<5} {m:<5} grid={grid} compile={int(comp)}: OOM")
                        torch.cuda.empty_cache()
                    except Exception as e:
                        print(f"  N={n:<5} {m:<5} grid={grid} compile={int(comp)}: "
                              f"{type(e).__name__}: {str(e)[:70]}")
                        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

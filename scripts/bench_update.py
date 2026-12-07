"""Stage-timed collect+update for the stagger slowdown hunt.

Runs the real trainer loop with cuda-synchronized stage boundaries so costs
attribute honestly: collect loop / aux fill / gae / minibatch loop (in 4
buckets of 32) / optimizer. Compares stagger on vs off on one GPU.
Usage: python scripts/bench_update.py [--n-envs 8192] [--stagger 0|1]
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


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-envs", type=int, default=8192)
    ap.add_argument("--stagger", type=int, default=1)
    ap.add_argument("--iters", type=int, default=3)
    args = ap.parse_args()

    cfg = TrainConfig(
        run_name="_benchupd", device="auto",
        env=EnvConfig(backend="torch", n_envs=args.n_envs, reward_mode="margin_econ",
                      seed0=3, stagger=bool(args.stagger)),
        model=ModelConfig(arch="joint", embed_dim=128, depth=4, n_heads=8),
        ppo=PPOTrainConfig(total_updates=1, horizon=64, minibatch_size=8192,
                           bf16=True, compile=True, collect_graphs=True,
                           ent_coef=1e-5, warmup_updates=1,
                           eval_every=10**9, checkpoint_every=10**9,
                           snapshot_every=0),
    )
    tr = PPOTrainer(cfg)
    print(f"stagger={bool(args.stagger)} N={args.n_envs}")
    lv = tr.collect_rollout()
    tr.update(lv)                        # warmup: compiles
    sync()

    for i in range(args.iters):
        t0 = time.perf_counter()
        lv = tr.collect_rollout()
        sync()
        t1 = time.perf_counter()
        # ---- update stages, manually mirrored from PPOTrainer.update ----
        from kfarm.rl.ppo import compute_gae
        cfgp = tr.cfg.ppo
        buf = tr.buffer
        adv, ret = compute_gae(buf.reward, buf.value, buf.done, lv.float(),
                               cfgp.gamma, cfgp.gae_lambda)
        sync()
        t2 = time.perf_counter()
        m = tr.update(lv)
        sync()
        t3 = time.perf_counter()
        print(f"  it{i}: collect={t1-t0:6.2f}s  gae_probe={t2-t1:5.2f}s  "
              f"full_update={t3-t2:6.2f}s")

    # per-minibatch forward/backward probe at update shapes (no env)
    n_obs = buf.T * buf.obs_batch
    f_obs = {k: v.reshape(n_obs, *v.shape[2:]) for k, v in buf.obs.items()}
    f_masks = {k: v.reshape(buf.T * buf.R, *v.shape[2:]) for k, v in buf.masks.items()}
    f_actions = {k: v.reshape(buf.T * buf.R, *v.shape[2:]) for k, v in buf.actions.items()}
    f_used = {k: v.reshape(buf.T * buf.R, *v.shape[2:]) for k, v in buf.used.items()}
    g_mb = 4096
    idx_g = torch.arange(g_mb, device=tr.device)
    idx_r = torch.stack([2 * idx_g, 2 * idx_g + 1], 1).reshape(-1)
    mb_obs = {k: v[idx_g] for k, v in f_obs.items()}
    mb_masks = {k: v[idx_r] for k, v in f_masks.items()}
    mb_act = {k: v[idx_r] for k, v in f_actions.items()}
    mb_used = {k: v[idx_r] for k, v in f_used.items()}
    tr.model.train()
    sync(); t0 = time.perf_counter()
    for _ in range(16):
        with tr._autocast():
            lp, ent, val, marg, hl = tr.model.evaluate_actions(
                mb_obs, mb_masks, mb_act, mb_used)
            loss = lp.float().mean() + val.float().mean() + ent.float().mean() * 0.0
        tr.optimizer.zero_grad(set_to_none=True)
        loss.backward()
    sync(); t1 = time.perf_counter()
    print(f"  bare fwd+bwd: {(t1-t0)/16*1000:.1f} ms/minibatch "
          f"(x128 = {(t1-t0)/16*128:.1f}s/update equivalent)")


if __name__ == "__main__":
    main()

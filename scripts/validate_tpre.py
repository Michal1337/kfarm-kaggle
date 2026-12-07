"""Validate the streamed (collect-time, side-stream) teacher pre-pass against
the serial bulk pre-pass on identical buffers, then time both modes.

Equivalence is checked per teacher head as max |logp diff|. Bitwise equality
is NOT expected: the bulk path runs chunk=4096 batches, the streamed path
runs per-step batches, and cuBLAS kernel selection differs by batch size.
Differences must sit at bf16 rounding scale (<= ~1e-2 in logp), harmless
under a 1e-3-weighted KL regularizer.

Usage (cluster, 1 GPU): python scripts/validate_tpre.py
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from kfarm.rl.config import TrainConfig, EnvConfig, PPOTrainConfig
from kfarm.rl.net import ModelConfig
from kfarm.rl.ppo import PPOTrainer, TEACHER_HEADS


def make_trainer(n_envs, collect_mode):
    cfg = TrainConfig(
        run_name="_tpre_val", device="auto",
        env=EnvConfig(backend="torch", n_envs=n_envs, reward_mode="margin_econ",
                      seed0=7, stagger=True),
        model=ModelConfig(arch="joint", embed_dim=128, depth=4, n_heads=8),
        ppo=PPOTrainConfig(total_updates=1, horizon=64, minibatch_size=8192,
                           bf16=True, compile=False, collect_graphs=False,
                           ent_coef=1e-6, warmup_updates=1,
                           teacher_prepass_collect=collect_mode,
                           eval_every=10**9, checkpoint_every=10**9,
                           snapshot_every=0),
    )
    tr = PPOTrainer(cfg)
    tr.promotions = 1                      # engage the teacher
    return tr


def main():
    assert torch.cuda.is_available(), "stream validation needs CUDA"

    # ---- equivalence: one streamed collect, then bulk on the same buffer ----
    tr = make_trainer(512, collect_mode=True)
    tr.collect_rollout()
    assert tr._tp_ready, "streamed prepass did not arm"
    streamed = {h: tr._tp_cache[h].clone() for h in TEACHER_HEADS}

    buf = tr.buffer
    T, R, n = buf.T, buf.R, buf.T * buf.R
    n_obs = T * buf.obs_batch
    f_obs = {k: v.reshape(n_obs, *v.shape[2:]) for k, v in buf.obs.items()}
    flat = lambda x: x.reshape(n, *x.shape[2:])
    bulk = tr._teacher_prepass({k: v for k, v in f_obs.items()},
                               {k: flat(v) for k, v in buf.masks.items()},
                               {k: flat(v) for k, v in buf.actions.items()},
                               {k: flat(v) for k, v in buf.used.items()}, n)
    print("head".ljust(12), "max|d_logp|   shape")
    worst = 0.0
    for h in TEACHER_HEADS:
        d = (streamed[h].float() - bulk[h].float()).abs().max().item()
        worst = max(worst, d)
        print(h.ljust(12), f"{d:.6f}      {tuple(streamed[h].shape)}")
    verdict = "OK" if worst <= 2e-2 else "FAIL (exceeds bf16 rounding scale)"
    print(f"equivalence: worst={worst:.6f} -> {verdict}")

    # ---- timing: 3 iterations each mode at a realistic size ----
    del tr, streamed, bulk
    torch.cuda.empty_cache()
    for mode, name in ((False, "bulk@update"), (True, "streamed@collect")):
        tr = make_trainer(4096, collect_mode=mode)
        tr.promotions = 1
        lv = tr.collect_rollout(); tr.update(lv)          # warmup
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(3):
            lv = tr.collect_rollout()
            tr.update(lv)
        torch.cuda.synchronize()
        print(f"{name}: {(time.perf_counter() - t0) / 3:.2f}s/iter")
        del tr, lv                       # free before the next mode constructs
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

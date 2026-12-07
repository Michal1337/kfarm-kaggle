"""Env phase-split timing + market lockstep depth histogram.

Pass A (compile_step=True, real collect config): cuda-synced timers wrapped
around the python-level phase calls (_compile_orders / _unit_phase /
_process_market / _end_of_day / _finish_step) plus model act. Per-phase syncs
serialize the pipeline, so the SPLIT is the signal, not the total — an
untimed loop measures the true total separately.

Pass B (compile_step=False so monkeypatching intercepts): histogram of the
lockstep depth actually REQUIRED by nasty pairs — is STATIC_PAIR_ROUNDS=16
paying for depth that never occurs? Depth upper bound per env = max over
players of remaining SELL/BUYP units entering the lockstep.

Usage: python scripts/bench_env_phase.py --ckpt runs/expS1_symlog_scratch/checkpoint_latest.pt
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from kfarm.rl.config import TrainConfig, EnvConfig, PPOTrainConfig
from kfarm.rl.net import ModelConfig
from kfarm.rl.ppo import PPOTrainer


def make_trainer(n_envs, compile_step):
    cfg = TrainConfig(
        run_name="_benchphase", device="auto",
        env=EnvConfig(backend="torch", n_envs=n_envs, reward_mode="margin_econ",
                      margin_econ_symlog=True, seed0=17, stagger=True,
                      compile_step=compile_step),
        model=ModelConfig(arch="joint", embed_dim=128, depth=4, n_heads=8),
        ppo=PPOTrainConfig(total_updates=1, horizon=64, minibatch_size=8192,
                           bf16=True, compile=True, collect_graphs=True,
                           eval_every=10**9, checkpoint_every=10**9,
                           snapshot_every=0),
    )
    return PPOTrainer(cfg)


def wrap_timed(obj, name, book):
    orig = getattr(obj, name)
    def timed(*a, **kw):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = orig(*a, **kw)
        torch.cuda.synchronize()
        book[name] = book.get(name, 0.0) + (time.perf_counter() - t0)
        return out
    setattr(obj, name, timed)


def rollout(tr, steps):
    obs, masks = tr.env.reset()
    with torch.no_grad():
        for _ in range(steps):
            with tr._autocast():
                out = tr.model.act(obs, masks)
            obs, masks, rew, dones, infos = tr.env.step(out.actions)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--n-envs", type=int, default=8192)
    ap.add_argument("--steps", type=int, default=64)
    args = ap.parse_args()

    # ---------------- pass A: timing split (compiled env) ----------------
    tr = make_trainer(args.n_envs, compile_step=True)
    if args.ckpt:
        tr.load_checkpoint(args.ckpt)
        print(f"policy: {args.ckpt} @ update {tr.update_idx}")
    rollout(tr, 8)                                   # warmup: compiles
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    rollout(tr, args.steps)
    torch.cuda.synchronize()
    true_total = time.perf_counter() - t0
    print(f"true rollout total ({args.steps} steps): {true_total:.2f}s "
          f"({1000 * true_total / args.steps:.1f} ms/step)")

    book = {}
    env = tr.env
    for name in ("_compile_orders", "_unit_phase", "_process_market",
                 "_end_of_day", "_finish_step"):
        wrap_timed(env, name, book)
    model_book = {}
    wrap_timed(tr.model, "act", model_book)
    rollout(tr, args.steps)
    total = sum(book.values()) + sum(model_book.values())
    print(f"\nphase split (timed pass; syncs inflate total to "
          f"{total:.2f}s — read RATIOS):")
    for name, v in sorted({**book, **model_book}.items(), key=lambda kv: -kv[1]):
        print(f"  {name:20s} {v:6.2f}s  {100 * v / total:5.1f}%  "
              f"{1000 * v / args.steps:6.2f} ms/step")

    del tr
    torch.cuda.empty_cache()

    # ---------------- pass B: lockstep depth histogram (eager) ----------------
    tr = make_trainer(args.n_envs, compile_step=False)
    if args.ckpt:
        tr.load_checkpoint(args.ckpt)
    env = tr.env
    hist = torch.zeros(102, dtype=torch.long, device=env.device)
    stats = {"lockstep_calls": 0, "nasty_rows": 0}
    orig_lock = env._lockstep_index
    OT_SELL, OT_BUYP = 1, 2  # match env constants below if import fails
    from kfarm.rl import torch_env as te
    ot_sell, ot_buyp = te.OT_SELL, te.OT_BUYP

    def probed(ot, it, q, max_iter, return_remaining=False):
        live = (ot == ot_sell) | (ot == ot_buyp)
        rem = torch.where(live, q, torch.zeros_like(q))
        depth = rem.max(dim=1).values                 # [N] per-env upper bound
        nz = depth[depth > 0]
        if nz.numel():
            hist.scatter_add_(0, nz.clamp(max=101).long(),
                              torch.ones_like(nz, dtype=torch.long))
            stats["nasty_rows"] += int(nz.numel())
        stats["lockstep_calls"] += 1
        return orig_lock(ot, it, q, max_iter, return_remaining=return_remaining)

    env._lockstep_index = probed
    rollout(tr, args.steps)
    h = hist.cpu()
    total_nasty = int(h.sum())
    n_idx = stats["lockstep_calls"] * args.n_envs
    print(f"\nlockstep depth over {args.steps} steps x {args.n_envs} envs:")
    print(f"  nasty env-indices: {total_nasty} of {n_idx} "
          f"({100 * total_nasty / max(n_idx, 1):.4f}%)")
    if total_nasty:
        cum = torch.cumsum(h, 0)
        for p in (0.5, 0.9, 0.99, 0.999, 1.0):
            k = int((cum >= p * total_nasty).nonzero()[0])
            print(f"  p{100 * p:5.1f} depth: {k}")
        print(f"  depth >16 (currently dropped): "
              f"{int(h[17:].sum())} ({100 * int(h[17:].sum()) / total_nasty:.2f}% of nasty)")


if __name__ == "__main__":
    main()

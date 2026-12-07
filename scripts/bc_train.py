"""Behavior-clone the reference agents into KfarmJointNet.

Loads BC shards (build_bc_dataset.py), flattens to per-seat rows, and
minimizes -logp of recorded actions via the exact evaluate_actions path
PPO uses (masked categorical + discretized-logistic-mixture NLL), so the
cloned policy is drop-in compatible with the PPO stack, the anchor pool,
and --resume kickstarts.

Output checkpoint: {model, update_idx: 0, bc_meta} — loadable by
PPOTrainer.load_checkpoint (optimizer/scheduler/rng restore are guarded).

Usage:
  python scripts/bc_train.py --shards <dir> --out bc_clone.pt
      [--epochs 3] [--batch 2048] [--lr 3e-4] [--val 0.05] [--device auto]
"""
import argparse
import glob
import os
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
import torch.nn.functional as F

from kfarm.rl.net import KfarmJointNet, U
from kfarm.rl.net import KfarmNet, ModelConfig


def load_shards(shard_dir, device):
    files = sorted(glob.glob(os.path.join(shard_dir, "*.pt")))
    assert files, f"no shards in {shard_dir}"
    obs, masks, labels = {}, {}, {}
    metas = []
    for f in files:
        d = torch.load(f, map_location="cpu", weights_only=False)
        T = d["meta"]["T"]
        metas.append(d["meta"])
        for k, v in d["obs"].items():
            obs.setdefault(k, []).append(v)
        for k, v in d["masks"].items():
            masks.setdefault(k, []).append(v)
        for k, v in d["labels"].items():
            labels.setdefault(k, []).append(v)
    obs = {k: torch.cat(v) for k, v in obs.items()}        # [N,2,...] game-major
    masks = {k: torch.cat(v) for k, v in masks.items()}
    labels = {k: torch.cat(v) for k, v in labels.items()}
    n = next(iter(obs.values())).shape[0]
    print(f"loaded {len(files)} shards, {n} game-steps ({2*n} seat-rows)")
    return obs, masks, labels, metas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=2048)   # game-steps (2 rows each)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--val", type=float, default=0.05)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    dev = ("cuda" if torch.cuda.is_available() else "cpu") \
        if args.device == "auto" else args.device

    obs, masks, labels, metas = load_shards(args.shards, dev)
    n = next(iter(obs.values())).shape[0]
    idx = torch.randperm(n)
    n_val = max(1, int(n * args.val))
    val_idx, train_idx = idx[:n_val], idx[n_val:]

    model = KfarmJointNet(ModelConfig(arch="joint", embed_dim=128, depth=4,
                                      n_heads=8)).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    total_steps = args.epochs * (len(train_idx) // args.batch + 1)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=total_steps, eta_min=args.lr * 0.1)

    INT_OBS = {"unit_tile"}          # embedding-index inputs (stored f16)
    BOOL_OBS = {"unit_active"}

    def batch_of(ids):
        bo = {}
        for k, v in obs.items():
            t = v[ids].to(dev, non_blocking=True)
            bo[k] = (t.long() if k in INT_OBS
                     else t.bool() if k in BOOL_OBS else t.float())
        bm = {k: v[ids].to(dev, non_blocking=True) for k, v in masks.items()}
        bl = {k: v[ids].to(dev, non_blocking=True).long() for k, v in labels.items()}
        return bo, bm, bl

    def bc_loss(bo, bm, bl):
        # evaluate_actions consumes game-shaped obs + row-shaped masks/actions
        B = next(iter(bo.values())).shape[0]
        rows_masks = {k: v.reshape(B * 2, *v.shape[2:]) for k, v in bm.items()
                      if k != "unit_active"}
        acts = {k: v.reshape(B * 2, *v.shape[2:]) for k, v in bl.items()}
        ua = bo["unit_active"].reshape(B * 2, U).bool()
        used = KfarmNet._used_masks(acts, ua)
        lp, ent, _v, _m, _full = model.evaluate_actions(bo, rows_masks, acts, used)
        return -lp.mean(), ent.mean()

    step = 0
    best_val = float("inf")
    for ep in range(args.epochs):
        model.train()
        perm = train_idx[torch.randperm(len(train_idx))]
        t0, run_loss = time.time(), 0.0
        nb = 0
        for i in range(0, len(perm) - args.batch + 1, args.batch):
            bo, bm, bl = batch_of(perm[i:i + args.batch])
            with torch.autocast(dev, dtype=torch.bfloat16,
                                enabled=(dev == "cuda")):
                loss, ent = bc_loss(bo, bm, bl)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            run_loss += float(loss)
            nb += 1
            step += 1
            if nb % 20 == 0:
                print(f"ep{ep} b{nb} loss={run_loss/nb:.4f} ent={float(ent):.2f} "
                      f"{time.time()-t0:.0f}s", flush=True)
        model.eval()
        with torch.no_grad():
            vl, vn = 0.0, 0
            for i in range(0, len(val_idx) - args.batch + 1, args.batch):
                bo, bm, bl = batch_of(val_idx[i:i + args.batch])
                with torch.autocast(dev, dtype=torch.bfloat16,
                                    enabled=(dev == "cuda")):
                    loss, _ = bc_loss(bo, bm, bl)
                vl += float(loss)
                vn += 1
            vl = vl / max(vn, 1)
        print(f"== epoch {ep}: train {run_loss/max(nb,1):.4f}  val {vl:.4f}",
              flush=True)
        if vl < best_val:
            best_val = vl
            torch.save({"model": model.state_dict(), "update_idx": 0,
                        "bc_meta": {"epoch": ep, "val_loss": vl,
                                    "episodes": len(metas)}}, args.out)
            print(f"   saved -> {args.out}", flush=True)
    print("BC TRAIN DONE", flush=True)


if __name__ == "__main__":
    main()

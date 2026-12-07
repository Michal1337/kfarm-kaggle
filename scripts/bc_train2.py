"""Behavior-clone ladder experts into KfarmNet2 (v2 OWL-ladder, obs v3).

Loads v2 BC shards (build_bc_dataset2.py) and minimizes -logp of the
lifted labels via the exact evaluate_actions path PPO uses, so the clone
is drop-in for --resume kickstarts and the anchor pool.

Seat selection (--select):
  winner  clone only the seat that won the game (default; ties clone none)
  money   clone every seat whose FINAL MONEY >= --clone-money
  margin  clone seats whose money margin over the opponent >= --margin
--min-money is an extra floor applied in every mode (default 0).
Both seats' obs still hydrate the joint state; an unselected seat's row is
in the batch with weight 0.

Loss masks from the shard: unit_loss_mask [U] (False where the expert's
intent was not expressible at that step) is ANDed into the used-mask of
the unit heads; sell_loss_mask [NP] into the sell heads. Those entries
contribute nothing, instead of being taught as "idle" / "do not sell".

Validation is held out BY EPISODE (--val-mode episode) or by TEAM (all
episodes of a random set of teams; --val-mode team), never by step:
adjacent steps of one game are near-duplicates, so a step split only
measures memorisation.

--head-weights "unit_gate=1,sell_gate=3,land_stage=20" scales each head's
log-prob term; default 1.0 everywhere (identical to the plain joint logp).

Usage:
  python scripts/bc_train2.py --shards <dir> --out bc2_clone.pt
      [--select winner|money|margin] [--clone-money 60000] [--margin 0]
      [--epochs 3] [--batch 512] [--lr 3e-4] [--val 0.05]
      [--val-mode episode|team] [--head-weights ...] [--ent-reg 0]
"""

import argparse
import glob
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch

from kfarm.rl import spec
from kfarm.rl.net import (C_READER, C_UNIT2, HEAD_ORDER, MIX_HEADS2,
                          OPP_SELL_CH as SELL_COL, KfarmNet2, ModelConfig,
                          model_cfg_record, zero_opp_sell_column)

U = spec.MAX_UNITS
NP = len(spec.PRODUCT_LIST)
UNIT_HEADS = ("unit_gate", "unit_verb", "unit_target", "unit_amount")
SELL_HEADS = ("sell_gate", "sell_amount")


def seat_weights(rewards, select, clone_money, margin, min_money):
    r0, r1 = float(rewards[0]), float(rewards[1])
    if select == "money":
        keep = (r0 >= clone_money, r1 >= clone_money)
    elif select == "winner":
        keep = (r0 > r1, r1 > r0)
    elif select == "margin":
        keep = (r0 - r1 >= margin, r1 - r0 >= margin)
    else:
        raise ValueError(f"unknown --select {select}")
    return torch.tensor([float(keep[0] and r0 >= min_money),
                         float(keep[1] and r1 >= min_money)])


def pad_pre_v3(obs):
    """Zero-pad a pre-obs-v3 shard to the v3 widths (the same transform the
    migrated clones received: the new channels are ignored by a zero-column
    stem until trained into)."""
    obs = dict(obs)
    u = obs["units"]
    if u.shape[-1] < C_UNIT2:
        obs["units"] = torch.cat(
            [u, torch.zeros(*u.shape[:-1], C_UNIT2 - u.shape[-1], dtype=u.dtype)], -1)
    r = obs["readers"]
    if r.shape[-1] < C_READER:
        obs["readers"] = torch.cat(
            [r, torch.zeros(*r.shape[:-1], C_READER - r.shape[-1], dtype=r.dtype)], -1)
    if "unit_last_verb" not in obs:
        obs["unit_last_verb"] = torch.zeros(u.shape[0], 2, U, dtype=torch.long)
    return obs


def load_shards(shard_dir, args):
    files = sorted(glob.glob(os.path.join(shard_dir, "*.pt")))
    assert files, f"no shards in {shard_dir}"
    obs, masks, labels = {}, {}, {}
    wrows, ulm, slm, episodes = [], [], [], []
    kept_seats = total_seats = n_pre_v3 = 0
    start = 0
    for f in files:
        d = torch.load(f, map_location="cpu", weights_only=False)
        meta = d["meta"]
        w = seat_weights(meta["rewards"], args.select, args.clone_money,
                         args.margin, args.min_money)
        total_seats += 2
        if args.min_quads > 1:
            # gpub channels 8 and 9 carry each seat's quad count / 4; keep a
            # seat only if it ever reached --min-quads quadrants
            g = d["obs"]["gpub"]          # `o` is not bound yet at this point
            q = (g[..., 8:10].float() * 4).round().reshape(-1, 2).amax(0)
            w = w * (q >= args.min_quads).float()
        if w.sum() == 0:
            continue
        kept_seats += int(w.sum())
        T = int(meta["T"])
        o = d["obs"]
        if o["units"].shape[-1] < C_UNIT2 or "unit_last_verb" not in o:
            o = pad_pre_v3(o)
            n_pre_v3 += 1
        if args.no_opp_sell:
            # train as if reader channel 8 had never been filled. Masking the
            # INPUT (not just the weight column) is what makes the column
            # stay at its init: with a constant-zero input it receives zero
            # gradient, and save() then zeroes it, so the clone computes the
            # same function whether or not the env feeds the channel.
            r = o["readers"]
            if r.shape[-1] > SELL_COL:
                r = r.clone()
                r[..., SELL_COL] = 0
                o = dict(o, readers=r)
        for k, v in o.items():
            obs.setdefault(k, []).append(v)
        for k, v in d["masks"].items():
            masks.setdefault(k, []).append(v)
        for k, v in d["labels"].items():
            labels.setdefault(k, []).append(v)
        wrows.append(w.view(1, 2).expand(T, 2).clone())
        ulm.append(d.get("unit_loss_mask",
                         torch.ones(T, 2, U, dtype=torch.bool)).bool())
        slm.append(d.get("sell_loss_mask",
                         torch.ones(T, 2, NP, dtype=torch.bool)).bool())
        episodes.append({"file": os.path.basename(f), "start": start,
                         "end": start + T,
                         "teams": [t for t in (meta.get("teams") or []) if t],
                         "rewards": meta["rewards"]})
        start += T
    assert episodes, "no seat selected under the current --select/--min-money"
    data = {
        "obs": {k: torch.cat(v) for k, v in obs.items()},
        "masks": {k: torch.cat(v) for k, v in masks.items()},
        "labels": {k: torch.cat(v) for k, v in labels.items()},
        "w": torch.cat(wrows),
        "unit_loss_mask": torch.cat(ulm),
        "sell_loss_mask": torch.cat(slm),
        "episodes": episodes,
    }
    n = next(iter(data["obs"].values())).shape[0]
    extra = ""
    if args.select == "money":
        extra = f", bar {int(args.clone_money)}"
    elif args.select == "margin":
        extra = f", margin {int(args.margin)}"
    print(f"loaded {len(episodes)}/{len(files)} episodes, {n} game-steps, "
          f"cloned seats {kept_seats}/{total_seats} (select={args.select}{extra}, "
          f"min-money {int(args.min_money)}); pre-v3 shards padded: {n_pre_v3}; "
          f"unit rows out of loss {int((~data['unit_loss_mask']).sum())}, "
          f"sell entries out of loss {int((~data['sell_loss_mask']).sum())}",
          flush=True)
    return data


def split_episodes(episodes, val_frac, mode, seed):
    """Held-out game-step indices by whole episode (or whole team)."""
    g = torch.Generator().manual_seed(seed)
    n = len(episodes)
    if mode == "team":
        teams = sorted({t for e in episodes for t in e["teams"]})
        order = [teams[i] for i in torch.randperm(len(teams), generator=g).tolist()]
        target = max(1, int(round(n * val_frac))) if n > 1 else 0
        val_teams, val_set = set(), set()
        for tm in order:
            if len(val_set) >= target:
                break
            val_teams.add(tm)
            val_set |= {i for i, e in enumerate(episodes) if tm in e["teams"]}
        info = (f"val by team: {len(val_teams)} held-out teams -> "
                f"{len(val_set)}/{n} episodes")
    elif mode == "episode":
        perm = torch.randperm(n, generator=g).tolist()
        n_val = max(1, int(round(n * val_frac))) if n > 1 else 0
        val_set = set(perm[:n_val])
        info = f"val by episode: {len(val_set)}/{n} episodes held out"
    else:
        raise ValueError(f"unknown --val-mode {mode}")
    cat = lambda xs: torch.cat(xs) if xs else torch.zeros(0, dtype=torch.long)
    train_idx = cat([torch.arange(e["start"], e["end"])
                     for i, e in enumerate(episodes) if i not in val_set])
    val_idx = cat([torch.arange(e["start"], e["end"])
                   for i, e in enumerate(episodes) if i in val_set])
    return train_idx, val_idx, info


def parse_head_weights(s):
    if not s:
        return None
    w = {}
    for item in s.split(","):
        item = item.strip()
        if not item:
            continue
        k, v = item.split("=")
        k = k.strip()
        if k not in HEAD_ORDER:
            raise SystemExit(f"--head-weights: unknown head {k!r}; "
                             f"heads are {', '.join(HEAD_ORDER)}")
        w[k] = float(v)
    return w or None


def weighted_logp(full, acts, used, weights, sampled):
    """Per-row joint logp with per-head weights (weights all 1.0 == the
    net's own joint logp, minus its zero-grad anchor)."""
    total = 0.0
    for head in HEAD_ORDER:
        lp = full[head]
        u = used[head].to(lp.dtype)
        if sampled and head in MIX_HEADS2:
            picked = lp[..., 0]
        else:
            picked = lp.gather(-1, acts[head].long().unsqueeze(-1)).squeeze(-1)
        total = total + weights.get(head, 1.0) * (picked * u).sum(-1)
    return total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--select", choices=("winner", "money", "margin"),
                    default="winner")
    ap.add_argument("--clone-money", type=float, default=60000)
    ap.add_argument("--margin", type=float, default=0.0)
    ap.add_argument("--min-money", type=float, default=0.0)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=512)   # game-steps
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--val", type=float, default=0.05)
    ap.add_argument("--val-mode", choices=("episode", "team"), default="episode")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--head-weights", default="",
                    help="comma list head=weight, e.g. sell_gate=3,land_stage=20")
    # entropy regularizer: raw BC saturates the softmaxes (near-
    # deterministic experts, no entropy pressure) and the clone becomes
    # ~5x more KL-sensitive per PPO step than an RL policy (measured:
    # kickstart_diag one-step KL 5.6 vs champion 1.2) -- both fine-tunes
    # shredded it at kl~0.25/update. The bonus keeps distributions
    # diffuse enough to survive the kickstart.
    ap.add_argument("--ent-reg", type=float, default=0.0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--min-quads", type=int, default=1,
                    help="keep only seats that reached this many quadrants "
                         "(4 = the rare land-maximalist games)")
    ap.add_argument("--no-masks", action="store_true",
                    help="clone without verb legality masks (tile_verb, unit_verb, "
                         "hire, land all open); for a legality_masks=false RL run")
    ap.add_argument("--no-opp-sell", action="store_true",
                    help="zero reader channel 8 (the opponent's selling rate) "
                         "in every shard and in the saved stem column")
    ap.add_argument("--model-config", default="",
                    help="yaml whose model: section defines the architecture "
                         "(defaults to the historical 128/4 v2 net)")
    args = ap.parse_args()
    dev = ("cuda" if torch.cuda.is_available() else "cpu") \
        if args.device == "auto" else args.device
    head_w = parse_head_weights(args.head_weights)
    torch.manual_seed(args.seed)

    data = load_shards(args.shards, args)
    obs, masks, labels, w = data["obs"], data["masks"], data["labels"], data["w"]
    ulm_all, slm_all = data["unit_loss_mask"], data["sell_loss_mask"]
    train_idx, val_idx, split_info = split_episodes(
        data["episodes"], args.val, args.val_mode, args.seed)
    print(f"{split_info}: train {len(train_idx)} game-steps, val {len(val_idx)}",
          flush=True)
    if head_w:
        print(f"head weights: {head_w}", flush=True)

    # The clone must have EXACTLY the architecture the RL run will load, so
    # --model-config takes it from that run's yaml. Without it, the hardcoded
    # 128/4 default silently disagrees with any resized or restructured arm
    # and the checkpoint fails to load (or worse, loads filtered).
    if args.model_config:
        from kfarm.rl.config import TrainConfig
        mcfg = TrainConfig.from_yaml(args.model_config).model
        print("model config from %s" % args.model_config, flush=True)
    else:
        mcfg = ModelConfig(arch="v2", board_grid=5, embed_dim=128,
                           depth=4, n_heads=8, mixture_k=4,
                           amount_stats="sampled", aux_margin=False)
    print("model: d=%d depth=%d heads=%d mlp=%.1f head_hidden=%s"
          % (mcfg.embed_dim, mcfg.depth, mcfg.n_heads, mcfg.mlp_ratio,
             getattr(mcfg, "head_hidden", True)), flush=True)
    model = KfarmNet2(mcfg).to(dev)
    print("params: %d" % sum(p.numel() for p in model.parameters()), flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    total_steps = args.epochs * (len(train_idx) // args.batch + 1)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=total_steps, eta_min=args.lr * 0.1)

    INT_OBS = {"unit_tile", "unit_last_verb"}
    BOOL_OBS = {"unit_active"}

    def batch_of(ids):
        bo = {}
        for k, v in obs.items():
            t = v[ids].to(dev, non_blocking=True)
            bo[k] = (t.long() if k in INT_OBS
                     else t.bool() if k in BOOL_OBS else t.float())
        bm = {k: v[ids].to(dev, non_blocking=True) for k, v in masks.items()}
        bl = {k: v[ids].to(dev, non_blocking=True).long()
              for k, v in labels.items()}
        bw = w[ids].to(dev, non_blocking=True)
        bulm = ulm_all[ids].to(dev, non_blocking=True)
        bslm = slm_all[ids].to(dev, non_blocking=True)
        return bo, bm, bl, bw, bulm, bslm

    def bc_loss(bo, bm, bl, bw, bulm, bslm):
        B = next(iter(bo.values())).shape[0]
        rows_masks = {k: v.reshape(B * 2, *v.shape[2:]) for k, v in bm.items()}
        acts = {k: v.reshape(B * 2, *v.shape[2:]) for k, v in bl.items()}
        ua = bo["unit_active"].reshape(B * 2, U).bool()
        if args.no_masks:
            # clone WITHOUT verb legality: the log-prob is taken over the
            # unmasked distribution, so every illegal verb the expert did not
            # pick is pushed down instead of ignored, and the clone carries
            # legality in its weights (a masked clone's illegal logits are
            # untrained noise: unmasked, bc6_nomask's init hired itself to
            # 46 money by u10). Quantity bounds (sell_upper, shed_stock,
            # carried) stay: they bound the amount heads, not the verbs.
            # Inactive unit slots stay closed: padding, not units.
            rows_masks["tile_verb"] = torch.ones_like(rows_masks["tile_verb"])
            rows_masks["unit_verb"] = ua.unsqueeze(-1).expand_as(rows_masks["unit_verb"]).clone()
            rows_masks["hire"] = torch.ones_like(rows_masks["hire"])
            rows_masks["land"] = torch.ones_like(rows_masks["land"])
        used = KfarmNet2._used(acts, ua)
        ulm = bulm.reshape(B * 2, U)
        for k in UNIT_HEADS:
            used[k] = used[k] & ulm
        slm = bslm.reshape(B * 2, NP)
        for k in SELL_HEADS:
            used[k] = used[k] & slm
        lp, ent, _v, _m, full = model.evaluate_actions(
            bo, rows_masks, acts, used)
        if head_w:
            lp = weighted_logp(full, acts, used, head_w, model.sampled)
        rw = bw.reshape(B * 2)
        loss = -(lp * rw).sum() / rw.sum().clamp(min=1.0)
        e = ent.mean() if torch.is_tensor(ent) else torch.tensor(0.0)
        if args.ent_reg > 0:
            loss = loss - args.ent_reg * e
        return loss, e

    def save(ep, vl):
        sd = model.state_dict()
        if args.no_opp_sell:
            sd = zero_opp_sell_column(sd)
        torch.save({"model": sd, "update_idx": 0,
                    "opp_sell": not args.no_opp_sell,
                    "model_cfg": model_cfg_record(mcfg),
                    "bc_meta": {"epoch": ep, "val_loss": vl,
                                "no_opp_sell": bool(args.no_opp_sell),
                                "no_masks": bool(args.no_masks),
                                "min_quads": int(args.min_quads),
                                "select": args.select,
                                "val_mode": args.val_mode,
                                "head_weights": head_w,
                                "n_episodes": len(data["episodes"]),
                                "n_train_steps": int(len(train_idx)),
                                "n_val_steps": int(len(val_idx))}},
                   args.out)
        print(f"   saved -> {args.out}", flush=True)

    best_val = float("inf")
    for ep in range(args.epochs):
        model.train()
        perm = train_idx[torch.randperm(len(train_idx))]
        t0, run_loss, nb = time.time(), 0.0, 0
        for i in range(0, len(perm) - args.batch + 1, args.batch):
            batch = batch_of(perm[i:i + args.batch])
            with torch.autocast(dev, dtype=torch.bfloat16,
                                enabled=(dev == "cuda")):
                loss, ent = bc_loss(*batch)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            run_loss += float(loss.detach())
            nb += 1
            if nb % 20 == 0:
                print(f"ep{ep} b{nb} loss={run_loss/nb:.4f} "
                      f"{time.time()-t0:.0f}s", flush=True)
        model.eval()
        with torch.no_grad():
            vl, vn = 0.0, 0
            for i in range(0, len(val_idx), args.batch):
                batch = batch_of(val_idx[i:i + args.batch])
                if float(batch[3].sum()) == 0:
                    continue
                with torch.autocast(dev, dtype=torch.bfloat16,
                                    enabled=(dev == "cuda")):
                    loss, _ = bc_loss(*batch)
                vl += float(loss.detach())
                vn += 1
            vl = vl / max(vn, 1)
        print(f"== epoch {ep}: train {run_loss/max(nb,1):.4f}  val {vl:.4f}"
              f"{'' if vn else '  (no validation episodes)'}", flush=True)
        if vn == 0 or vl < best_val:
            best_val = vl
            save(ep, vl if vn else None)
    print("BC2 TRAIN DONE", flush=True)


if __name__ == "__main__":
    main()

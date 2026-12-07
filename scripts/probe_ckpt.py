"""Behavioral probe: load a checkpoint and PLAY it (no training).

Answers: does a saved policy reproduce its training-time performance when
simply replayed? Reports final-money stats (self-play, stochastic and
deterministic) and headline action frequencies.

Usage: python scripts/probe_ckpt.py --ckpt runs/v2_scout_anchor/checkpoint_last_best.pt \
           [--which model|last_best] [--games 64] [--arch joint]
"""

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from kfarm.rl import spec
from kfarm.rl.net import KfarmNet, ModelConfig
from kfarm.rl.torch_env import TorchVecEnv


def run_games(net, device, games, deterministic, arch, seed):
    env = TorchVecEnv(games, device=device, reward_mode="margin_econ", seed=seed,
                      obs_mode="joint" if arch == "joint" else "rows")
    obs, masks = env.reset()
    op_counts = torch.zeros(spec.N_OPS, dtype=torch.long)
    sell_units = 0
    seed_buys = 0
    turns = 0
    with torch.no_grad():
        while True:
            out = net.act(obs, masks, deterministic=deterministic)
            op_counts += torch.bincount(out.actions["unit_op"].reshape(-1).cpu(),
                                        minlength=spec.N_OPS)
            sell_units += int(out.actions["sell"].sum())
            seed_buys += int((out.actions["buy_seed"] > 0).sum())
            obs, masks, _, dones, infos = env.step(out.actions)
            turns += 1
            if infos is not None:
                money = infos["money"].cpu()
                beh = {k: infos[k].cpu() for k in
                       ("harvested", "sell_revenue", "sell_units", "plants")
                       if k in infos}
                return money, op_counts, sell_units, seed_buys, turns, beh


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--which", default="model", choices=["model", "last_best"])
    ap.add_argument("--games", type=int, default=64)
    ap.add_argument("--arch", default="joint")
    ap.add_argument("--embed-dim", type=int, default=128)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--seed", type=int, default=424242)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = ModelConfig(arch=args.arch, embed_dim=args.embed_dim, depth=args.depth)
    if args.arch == "joint":
        from kfarm.rl.net import KfarmJointNet
        net = KfarmJointNet(cfg).to(device)
    else:
        net = KfarmNet(cfg).to(device)
    ck = torch.load(args.ckpt, map_location=device, weights_only=True)
    net.load_state_dict(ck[args.which])
    net.eval()
    print(f"loaded {args.which} from {args.ckpt} "
          f"(saved at update {ck.get('update_idx')}, promotions {ck.get('promotions')})")

    for det in (False, True):
        money, ops, sells, seedb, turns, beh = run_games(
            net, device, args.games, det, args.arch, args.seed)
        mode = "deterministic" if det else "stochastic  "
        print(f"[{mode}] money mean={money.mean():8.1f}  min={money.min():8.1f}  "
              f"max={money.max():8.1f}  (2x{args.games} seats, {turns} turns)")
        if beh:
            h = float(beh["harvested"].float().mean())
            r = float(beh["sell_revenue"].float().mean())
            u = float(beh["sell_units"].float().mean())
            p = float(beh["plants"].float().mean())
            spend = 3000.0 + r - float(money.float().mean())
            print(f"          harvested={h:.1f}  sold_units={u:.1f}  revenue={r:.0f}  "
                  f"avg_price={r / max(u, 1):.1f}  plants={p:.1f}  "
                  f"total_spend={spend:.0f}")
        total_ops = int(ops.sum())
        top = torch.topk(ops, 6)
        names = []
        for v, i in zip(top.values.tolist(), top.indices.tolist()):
            if i < 4:
                nm = spec.OP_MOVES[i]
            elif i < 15:
                nm = spec.OP_SIMPLE[i - 4]
            elif i < spec._PICKUP0:
                nm = f"PLANT_{spec.CROP_LIST[i - spec._PLANT0][:4]}"
            elif i < spec._PLACE0:
                nm = f"PICKUP_{spec.CARRYABLE[i - spec._PICKUP0][:4]}"
            else:
                nm = f"PLACE_{spec.CARRYABLE[i - spec._PLACE0][:4]}"
            names.append(f"{nm}:{100*v/max(total_ops,1):.0f}%")
        print(f"          top ops: {'  '.join(names)}  | sell units total={sells}  "
              f"seed-buy actions={seedb}")


if __name__ == "__main__":
    main()

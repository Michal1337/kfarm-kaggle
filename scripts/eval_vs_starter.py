"""Standalone absolute eval: checkpoint vs the scripted starter bot.

Usage: python scripts/eval_vs_starter.py --ckpt <path> [--games 32] [--arch joint]
"""

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from kfarm.rl.net import KfarmNet, ModelConfig
from kfarm.rl.scripted_torch import torch_starter
from kfarm.rl.torch_env import TorchVecEnv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--which", default="model", choices=["model", "last_best"])
    ap.add_argument("--games", type=int, default=32)
    ap.add_argument("--arch", default="joint")
    ap.add_argument("--embed-dim", type=int, default=128)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--seed", type=int, default=777000)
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
    print(f"ckpt update={ck.get('update_idx')} promotions={ck.get('promotions')}")

    env = TorchVecEnv(args.games, device=device, reward_mode="margin_econ", seed=args.seed,
                      obs_mode="joint" if args.arch == "joint" else "rows")
    cur_seat = torch.tensor([i % 2 for i in range(args.games)], device=device)
    row_is_cur = torch.zeros(2 * args.games, dtype=torch.bool, device=device)
    row_is_cur[2 * torch.arange(args.games, device=device) + cur_seat] = True
    obs, masks = env.reset()
    with torch.no_grad():
        while True:
            out = net.act(obs, masks)
            bot = torch_starter(env)
            actions = {k: torch.where(row_is_cur.view(-1, *([1] * (v.dim() - 1))),
                                      out.actions[k], v) for k, v in bot.items()}
            obs, masks, _, _, infos = env.step(actions)
            if infos is not None:
                w = infos["winner"].cpu()
                m = infos["money"].cpu()
                sel = cur_seat.cpu()
                mm = m.gather(1, sel.view(-1, 1)).squeeze(-1)
                ms = m.gather(1, (1 - sel).view(-1, 1)).squeeze(-1)
                wins = int((w == sel).sum())
                ties = int((w == -1).sum())
                n = args.games
                print(f"model vs starter: {wins}W {n - wins - ties}L {ties}T  "
                      f"win_rate={(wins + 0.5 * ties) / n:.3f}")
                print(f"money  model mean={mm.float().mean():8.1f} max={mm.max():8.1f}   "
                      f"starter mean={ms.float().mean():8.1f}")
                break


if __name__ == "__main__":
    main()

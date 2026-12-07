"""Endgame behavior probe: how does a checkpoint's policy play the last days?

Runs N synced self-play episodes with the checkpoint's policy and traces the
final ~5 days turn by turn: mean money, mean phi (money+assets), product
stock units, cumulative sells, plants. The liquidation question in numbers:
what fraction of pre-endgame wealth is converted to cash by the bell?

Usage: python scripts/probe_behavior.py --ckpt <path> [--n 256]
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from kfarm.rl.config import TrainConfig, EnvConfig, PPOTrainConfig
from kfarm.rl.net import ModelConfig
from kfarm.rl.ppo import PPOTrainer
from kfarm.rl.torch_env import NP


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--seed", type=int, default=424)
    args = ap.parse_args()

    cfg = TrainConfig(
        run_name="_probe", device="auto",
        env=EnvConfig(backend="torch", n_envs=args.n, reward_mode="margin_econ",
                      margin_econ_symlog=True, seed0=args.seed, stagger=False),
        model=ModelConfig(arch="joint", embed_dim=128, depth=4, n_heads=8),
        ppo=PPOTrainConfig(total_updates=1, horizon=64, minibatch_size=8192,
                           bf16=True, compile=False, collect_graphs=False,
                           eval_every=10**9, checkpoint_every=10**9,
                           snapshot_every=0),
    )
    tr = PPOTrainer(cfg)
    tr.load_checkpoint(args.ckpt)
    print(f"ckpt: {args.ckpt} @ update {tr.update_idx}")
    env = tr.env
    obs, masks = env.reset()

    marks = {}
    rew_tail = {}                        # t -> [N,2] seat rewards (zero-sum)
    tr.model.eval()
    with torch.no_grad():
        for t in range(719):
            with tr._autocast():
                out = tr.model.act(obs, masks)
            obs, masks, rew, dones, infos = env.step(out.actions)
            if t >= 595:
                rew_tail[t] = rew.view(args.n, 2).clone()
                marks[t] = (
                    float(env.money.mean()),
                    float(env._phi().mean()),
                    float(env.shed[:, :, :NP].sum(-1).float().mean()),
                    float(env.stat_sell_units.float().mean()),
                    float((env.kind == 2).float().sum(-1).mean()),   # K_PLANT=2
                )
                if bool(dones.any()):
                    final_m = infos["money"].float()
    # rewards are zero-sum per pair, so report the WINNER's side: reward of
    # the seat that ends the episode richer (does the winner earn its margin
    # in the endgame, i.e. liquidation credit, or earlier?)
    win_seat = (final_m[:, 1] > final_m[:, 0]).long()            # [N]
    idx = torch.arange(args.n, device=win_seat.device)
    final_money = float(final_m.mean())     # from terminal infos, pre-reset
    phi_ref = marks[600][1]
    print(f"\n turn | money  | phi    | stock | cum_sells | plants | r_win  | |r|")
    for t in (600, 620, 640, 660, 680, 690, 700, 706, 710, 714, 716, 717, 718):
        m = marks[t]
        rw = float(rew_tail[t][idx, win_seat].mean())
        ra = float(rew_tail[t].abs().mean())
        print(f" {t:4d} | {m[0]:6.0f} | {m[1]:6.0f} | {m[2]:5.1f} | {m[3]:9.1f} "
              f"| {m[4]:5.1f} | {rw:+.4f} | {ra:.4f}")
    r_win_tail = sum(float(rew_tail[t][idx, win_seat].mean())
                     for t in range(646, 719))
    print(f" winner-side reward, last 3 days total: {r_win_tail:+.3f} "
          f"(of symlog(margin)+1 total)")
    sells_last3d = marks[718][3] - marks[646][3]
    sells_mid3d = marks[646][3] - marks[600][3] * (646 - 574) / 46 if False else marks[646][3]
    print(f"\n liquidation: money_end={final_money:.0f} vs phi@600={phi_ref:.0f} "
          f"-> {100 * final_money / max(phi_ref, 1):.1f}% of day-25 wealth converted")
    print(f" sells in last 3 days: {sells_last3d:.1f} per game")
    print(f" stock at bell: {marks[718][2]:.1f} units (written off)")


if __name__ == "__main__":
    main()

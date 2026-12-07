"""Per-head entropy of several checkpoints on the SAME states.

The first checkpoint plays sampled self-play (staggered, every game phase)
and its states, actions and used-masks are recorded every few steps; every
checkpoint is then evaluated on exactly those states. Entropy per head is the
mean over the rows where that head was used (the rows the loss sees), plus
the share of rows that use it. Shows which decisions spread out or collapse.

Usage: head_entropy.py --config cfg.yaml NAME=path [NAME=path ...] [--envs 512] [--steps 240]
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch

from kfarm.rl.config import TrainConfig
from kfarm.rl.net import HEAD_ORDER, MIX_HEADS2, categorical_entropy
from kfarm.rl.ppo import resolve_device
from kfarm.rl.torch_env import TorchVecEnv
from roundrobin import load


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("ckpts", nargs="+")
    ap.add_argument("--envs", type=int, default=512)
    ap.add_argument("--steps", type=int, default=240)
    ap.add_argument("--every", type=int, default=12)
    a = ap.parse_args()
    cfg = TrainConfig.from_yaml(a.config)
    dev = resolve_device(cfg.device)
    named = [c.split("=", 1) for c in a.ckpts]
    named = [(n, p) for n, p in named if os.path.exists(p) or print("missing, skipped:", n, p)]
    nets = [(n, load(p, cfg, dev)) for n, p in named]
    gen = nets[0][1]
    env = TorchVecEnv(a.envs, device=dev, reward_mode="margin_econ", seed=31337, obs_mode="v2",
                      market_mode="fast", compile_step=False, stagger=True)
    obs, masks = env.reset()
    snaps = []
    with torch.no_grad():
        for t in range(a.steps):
            out = gen.act(obs, masks, deterministic=False)
            if t >= 24 and t % a.every == 0:
                snaps.append(({k: v.clone() for k, v in obs.items()},
                              {k: v.clone() for k, v in masks.items()},
                              {k: v.clone() for k, v in out.actions.items()},
                              {k: v.clone() for k, v in out.used.items()}))
            obs, masks, _, _, _ = env.step(out.actions)
    print("states: %d snapshots x %d rows, generator %s" % (len(snaps), 2 * a.envs, nets[0][0]))
    table = {}
    with torch.no_grad():
        for name, net in nets:
            acc = {h: [0.0, 0.0, 0.0] for h in HEAD_ORDER}     # ent sum, used count, rows
            for o, m, act, used in snaps:
                _, _, _, _, logp = net.evaluate_actions(o, m, act, used)
                for h in HEAD_ORDER:
                    lp = logp[h]
                    if net.sampled and h in MIX_HEADS2:
                        ent = lp[..., 1].float()
                    else:
                        ent = categorical_entropy(lp).float()
                    u = used[h].to(ent.dtype)
                    acc[h][0] += float((ent * u).sum())
                    acc[h][1] += float(u.sum())
                    acc[h][2] += float(u.numel())
            table[name] = acc
    names = [n for n, _ in nets]
    print("\nmean entropy per head over the rows that use it (share of rows using it)")
    print("%-14s %8s  " % ("head", "used") + "  ".join("%12s" % n[:12] for n in names))
    for h in HEAD_ORDER:
        c = table[names[0]][h]
        share = c[1] / max(c[2], 1)
        print("%-14s %7.1f%%  " % (h, 100 * share) + "  ".join(
            "%12.3f" % (table[n][h][0] / max(table[n][h][1], 1)) for n in names))
    print("HEAD ENTROPY DONE")


if __name__ == "__main__":
    main()

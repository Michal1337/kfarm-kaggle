"""Head-to-head evaluation: checkpoint vs checkpoint or vs scripted agent.

Usage:
    python scripts/eval_match.py --a runs/baseline/checkpoint_last_best.pt --b starter --games 20
    python scripts/eval_match.py --a ckpt1.pt --b ckpt2.pt --games 50 --config configs/baseline.yaml
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kfarm.agents import AGENTS
from kfarm.engine import Engine
from kfarm.rl import spec
from kfarm.rl.config import TrainConfig
from kfarm.rl.net import KfarmNet
from kfarm.rl.ppo import obs_to_torch, masks_to_torch, resolve_device


def load_policy(path, cfg, device):
    net = KfarmNet(cfg.model).to(device)
    ck = torch.load(path, map_location=device, weights_only=True)
    net.load_state_dict(ck["model"] if "model" in ck else ck)
    net.eval()
    return net


def policy_actor(net, device, deterministic=False):
    @torch.no_grad()
    def act(engine, seat):
        obs = {k: np.expand_dims(v, 0) for k, v in spec.encode_obs(engine, seat).items()}
        masks = {k: np.expand_dims(v, 0) for k, v in spec.compute_masks(engine, seat).items()}
        out = net.act(obs_to_torch(obs, device), masks_to_torch(masks, device),
                      deterministic=deterministic)
        act_np = {k: v[0].cpu().numpy() for k, v in out.actions.items()}
        return spec.ground_actions(engine, seat, act_np)
    return act


def scripted_actor(name):
    agent = AGENTS[name]
    def act(engine, seat):
        return agent(engine.observe(seat))
    return act


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="checkpoint path or scripted agent name")
    ap.add_argument("--b", required=True)
    ap.add_argument("--games", type=int, default=20)
    ap.add_argument("--config", default="configs/baseline.yaml")
    ap.add_argument("--seed0", type=int, default=5000)
    ap.add_argument("--deterministic", action="store_true")
    args = ap.parse_args()

    cfg = TrainConfig.from_yaml(args.config)
    device = resolve_device(cfg.device)

    def make(side):
        if side in AGENTS:
            return scripted_actor(side)
        return policy_actor(load_policy(side, cfg, device), device,
                            args.deterministic)

    actor_a, actor_b = make(args.a), make(args.b)
    results = []
    for g in range(args.games):
        seat_a = g % 2
        eng = Engine(seed=args.seed0 + g)
        actors = [actor_a, actor_b] if seat_a == 0 else [actor_b, actor_a]
        while not eng.done:
            eng.step([actors[0](eng, 0), actors[1](eng, 1)])
        money_a = eng.rewards[seat_a]
        money_b = eng.rewards[1 - seat_a]
        results.append((money_a, money_b))
        print(f"game {g}: A(seat{seat_a})={money_a:.0f}  B={money_b:.0f}")

    wins = sum(a > b for a, b in results)
    ties = sum(a == b for a, b in results)
    print(f"\nA vs B: {wins}W {len(results)-wins-ties}L {ties}T  "
          f"win_rate={(wins + 0.5*ties)/len(results):.3f}  "
          f"A_money_mean={np.mean([a for a, _ in results]):.0f}  "
          f"B_money_mean={np.mean([b for _, b in results]):.0f}")


if __name__ == "__main__":
    main()

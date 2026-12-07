"""Measure what a FRESH (untrained) policy does to its bank account, per
init mode. The from-scratch failure mode under win rewards is a turn-1
bankruptcy on both seats -> every game a 0-0 tie -> zero winner signal.
A good init keeps money alive long enough for wins/losses to exist.

Usage: init_probe.py [anchored|budget ...]  (default: both)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch

from kfarm.rl.config import TrainConfig, EnvConfig, PPOTrainConfig
from kfarm.rl.net import ModelConfig
from kfarm.rl.ppo import PPOTrainer

N = 512
STEPS = 719
CHECK = (1, 2, 3, 5, 10, 20, 40, 60, 120, 360, 718)

modes = sys.argv[1:] or ["anchored", "budget"]
for mode in modes:
    torch.manual_seed(31)
    cfg = TrainConfig(
        run_name="_initprobe", device="cpu",
        env=EnvConfig(backend="torch", n_envs=N, reward_mode="margin_econ",
                      seed0=91, stagger=False),
        model=ModelConfig(arch="joint", embed_dim=128, depth=4, n_heads=8,
                          init_mode=mode),
        ppo=PPOTrainConfig(total_updates=1, horizon=64, minibatch_size=8192,
                           bf16=False, compile=False, collect_graphs=False,
                           eval_every=10**9, checkpoint_every=10**9,
                           snapshot_every=0),
    )
    tr = PPOTrainer(cfg)
    env = tr.env
    obs, masks = env.reset()
    tr.model.eval()
    print(f"===== INIT PROBE mode={mode} N={N} =====")
    alive_ct = None
    with torch.no_grad():
        for t in range(STEPS):
            out = tr.model.act(obs, masks)
            obs, masks, rew, dones, infos = env.step(out.actions)
            step_n = t + 1
            if step_n in CHECK:
                m = env.money.float()
                q = torch.quantile(m.flatten(),
                                   torch.tensor([0.1, 0.5, 0.9]))
                alive = (m > 100).float().mean()
                land = env.quads.float().mean() if hasattr(env, "quads") else float("nan")
                print(f"  step {step_n:>4}: money p10/p50/p90 = "
                      f"{q[0]:>6.0f}/{q[1]:>6.0f}/{q[2]:>6.0f}  "
                      f"alive(>100) = {alive:.1%}  plots/seat = {land:.2f}")
            if bool(dones.any()):
                money = infos["money"].float()
    m0, m1 = money[:, 0], money[:, 1]
    margin = (m0 - m1)
    ties = (margin == 0).float().mean()
    print(f"  FINAL: money mean={money.mean():.0f} max={money.max():.0f}  "
          f"|margin| p50={margin.abs().median():.0f}  ties={ties:.1%}  "
          f"decided={(1 - ties):.1%}")
print("INIT PROBE DONE")

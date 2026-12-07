"""One checkpoint, vs starter, under BOTH market modes: which harness lies?

  torch gate (static) said 72k; official engine said 39.4k; the bare-start
  self-play audit (fast) said 39.7k. This fills in the missing cell.

Usage: starter_matrix.py <ckpt> [n_games]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch

from kfarm.rl.config import TrainConfig, EnvConfig, PPOTrainConfig
from kfarm.rl.net import ModelConfig
from kfarm.rl.ppo import PPOTrainer
from kfarm.rl.torch_env import TorchVecEnv

CKPT = sys.argv[1]
N = int(sys.argv[2]) if len(sys.argv) > 2 else 512
cfg = TrainConfig(
    run_name="_starmat", device="auto",
    env=EnvConfig(backend="torch", n_envs=N, reward_mode="margin_econ",
                  margin_econ_symlog=True, margin_econ_pot="sqrt",
                  econ_melt_turns=720, value_land=True, phi_liquid=True,
                  seed0=131, stagger=False, compile_unit=False,
                  compile_obs=False, compile_step=False),
    model=ModelConfig(arch="joint", embed_dim=128, depth=4, n_heads=8,
                      aux_margin=False),
    ppo=PPOTrainConfig(total_updates=1, horizon=64, minibatch_size=8192,
                       bf16=False, compile=False, collect_graphs=False,
                       eval_every=10**9, checkpoint_every=10**9, snapshot_every=0),
)
tr = PPOTrainer(cfg)
tr.load_checkpoint(CKPT)
tr.model.eval()

for mode in ("static", "fast"):
    tr._eval_envs = {"starter": TorchVecEnv(
        N, device=tr.device, reward_mode="margin_econ", seed=777_000,
        obs_mode="joint", market_mode=mode,
        compile_step=(mode == "static"))}
    wr, mm, ms = tr.evaluate_vs_starter(n_games=N)[:3] if False else (None, None, None)
    out = tr.evaluate_vs_starter(n_games=N)
    print("market=%-7s ->" % mode, out)

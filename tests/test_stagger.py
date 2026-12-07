"""Staggered-envs invariants. Run: python tests/test_stagger.py

1. schedule   — dones occur ONLY at global phase-22 steps, exactly the group
                whose local step is 718; idle envs are exactly the group that
                finished 1 step earlier
2. isolation  — idle envs' state is frozen (fresh) and their reward is 0
3. clocks     — obs day features differ across groups and match local time
4. smoke      — a few PPO updates end-to-end with stagger on
"""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kfarm.rl import spec
from kfarm.rl.torch_env import TorchVecEnv
from kfarm.rl.config import TrainConfig, EnvConfig, PPOTrainConfig
from kfarm.rl.net import ModelConfig
from kfarm.rl.ppo import PPOTrainer


def _pass_actions(env):
    rows = env.rows
    z = lambda n: torch.zeros(rows, n, dtype=torch.long, device=env.device)
    a = {"unit_op": torch.full((rows, spec.MAX_UNITS), spec.OP_PASS,
                               dtype=torch.long, device=env.device),
         "unit_target": z(spec.MAX_UNITS),
         "unit_qty": z(spec.MAX_UNITS), "sell": z(9), "buy": z(2),
         "buy_seed": z(5), "buy_animal": z(3), "hire": z(1), "land": z(1)}
    return a


def test_schedule_and_isolation(turns=80):
    N = 60                                     # 2 envs per offset group
    env = TorchVecEnv(N, seed=3, obs_mode="joint", stagger=True,
                      reward_mode="margin_econ")
    obs, masks = env.reset()
    money0 = env.money.clone()
    for t in range(turns):
        step = env.t
        obs, masks, rew, dones, infos = env.step(_pass_actions(env))
        d = dones.view(N, 2)[:, 0]
        if step % 24 == 22:
            expect = ((step + env.ep_off) % 720) == 718
            assert torch.equal(d, expect), f"done mask wrong at t={step}"
            assert infos is not None and torch.equal(
                infos["env_idx"], expect.nonzero(as_tuple=True)[0])
        else:
            assert not d.any(), f"stray done at t={step}"
            assert infos is None
        # idle envs must contribute exactly zero reward
        idle = env._idle
        if idle.any():
            r = rew.view(N, 2)[idle]
            assert (r == 0).all(), "idle env got nonzero reward"
    # all-PASS play: money never changes except via resets (back to start)
    assert torch.equal(env.money, money0), "money drifted under PASS-only play"
    print("  schedule + isolation OK")


def test_clock_features():
    N = 60
    env = TorchVecEnv(N, seed=4, obs_mode="joint", stagger=True)
    obs, _ = env.reset()
    day_feat = obs["gpub"][:, 0]               # local day / 30
    lt = (env.t + env.ep_off) % 720
    lt = torch.where(lt == 719, torch.zeros_like(lt), lt)
    expect = (lt // 24).float() / 30.0
    assert torch.allclose(day_feat, expect, atol=1e-6), "day feature mismatch"
    assert day_feat.unique().numel() == 30, "expected 30 distinct group days"
    # hour features must be GLOBAL (identical across groups)
    assert obs["gpub"][:, 1].unique().numel() == 1, "hour not global"
    print("  clock features OK")


def test_smoke_train_stagger():
    torch.manual_seed(0)
    cfg = TrainConfig(
        run_name="_smoke_stagger", device="cpu",
        env=EnvConfig(backend="torch", n_envs=60, reward_mode="margin_econ", seed0=9,
                      stagger=True),
        model=ModelConfig(arch="v2", board_grid=5, embed_dim=32, depth=1, n_heads=2,
                          mlp_ratio=2.0),
        ppo=PPOTrainConfig(total_updates=2, horizon=26, minibatch_size=64,
                           warmup_updates=1, eval_every=10**9,
                           checkpoint_every=10**9, snapshot_every=0),
    )
    tr = PPOTrainer(cfg)
    tr.train()
    assert tr.update_idx == 2
    print("  stagger smoke train OK")


if __name__ == "__main__":
    test_schedule_and_isolation()
    test_clock_features()
    test_smoke_train_stagger()
    print("All stagger tests passed.")

"""Exploration floor (net.floor_mix, ppo.explore_floor): the math, the
collect/update consistency the PPO ratio depends on, argmax unchanged, and
the floor holding against a head pushed to never."""

import sys

import torch

sys.path.insert(0, ".")

from kfarm.rl.net import KfarmNet2, floor_mix, model_cfg_from_yaml, categorical_sample
from kfarm.rl.torch_env import TorchVecEnv

FLOOR = {"animal_gate": 0.003, "land_stage": 0.004}


def setup(seed=0):
    torch.manual_seed(seed)
    net = KfarmNet2(model_cfg_from_yaml("configs/bc6_ch8.yaml")).eval()
    env = TorchVecEnv(4, device="cpu", obs_mode="v2", market_mode="fast",
                      compile_unit=False, compile_obs=False, compile_step=False)
    obs, masks = env.reset()
    return net, obs, masks


def test_floor_mix_math():
    logp = torch.log_softmax(torch.tensor([[5.0, -30.0, 0.0, -30.0]]), -1)
    mask = torch.tensor([[True, True, False, True]])
    out = floor_mix(logp, mask, 0.03)
    p = out.exp()
    assert abs(float(p.sum()) - 1.0) < 1e-6
    assert float(p[0, 2]) < 1e-30                          # illegal stays out
    assert float(p[0, 1]) >= 0.01 - 1e-9 and float(p[0, 3]) >= 0.01 - 1e-9
    assert torch.equal(floor_mix(logp, mask, 0.0), logp)   # off = untouched


def _lp_gap(net, obs, masks, seed):
    torch.manual_seed(seed)
    with torch.no_grad():
        out = net.act(obs, masks, deterministic=False)
        total_lp, _, _, _, _ = net.evaluate_actions(obs, masks, out.actions, out.used)
    return float((out.logp.float() - total_lp.float()).abs().max())


def test_collect_and_update_logp_agree_with_the_floor():
    net, obs, masks = setup()
    base = max(_lp_gap(net, obs, masks, s) for s in range(5))
    net.explore_floor = dict(FLOOR)
    floored = max(_lp_gap(net, obs, masks, s) for s in range(5))
    assert base < 1e-3, base
    assert floored < 1e-3, floored


def test_argmax_play_is_unchanged():
    net, obs, masks = setup(1)
    with torch.no_grad():
        a = net.act(obs, masks, deterministic=True).actions
        net.explore_floor = dict(FLOOR)
        b = net.act(obs, masks, deterministic=True).actions
    for k in a:
        assert torch.equal(a[k], b[k]), k


def test_floor_holds_against_a_head_pushed_to_never():
    net, obs, masks = setup(2)
    with torch.no_grad():
        net.head_land.out.weight.zero_()
        net.head_land.out.bias.copy_(torch.tensor([0.0, -40.0, -40.0, -40.0]))
        net.explore_floor = dict(FLOOR)
        with torch.no_grad():
            out = net.act(obs, masks, deterministic=True)
        _, _, _, _, logp = net.evaluate_actions(obs, masks, out.actions, out.used)
    p = logp["land_stage"].exp()[:, 0]                   # [rows, N_LAND]
    live = masks["land"]
    buy = p.masked_fill(~live, 0.0)[:, 1:].sum(-1)       # the one live buy option
    assert torch.allclose(buy, torch.full_like(buy, 0.002), atol=1e-6), buy
    # and sampled: the buy option comes up at the floor's rate
    lp = logp["land_stage"][:, 0][:1].expand(200_000, -1)
    draws = categorical_sample(lp, False)
    rate = float((draws > 0).float().mean())
    assert 0.0014 < rate < 0.0026, rate

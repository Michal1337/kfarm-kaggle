"""KfarmNet2 / spec2 invariants.

1. mixture [lo, hi]: sampler, point-logp and grid agree; no mass outside.
2. translate_actions: pass -> PASS, on-target -> verb op, else GOTO.
3. masks: verb legality matches hand-derived facts on a fresh env.
4. end-to-end: act -> env.step for a full day, shapes stable.
5. collect logp == update logp (act vs evaluate_actions), fp32 CPU.
6. leakage: perturbing player-1 private obs never changes player-0 outputs.
"""

import math

import pytest
import torch

from kfarm.rl import spec
from kfarm.rl.net import ModelConfig
from kfarm.rl.net import (KfarmNet2, mix_sample2, mix_logp_at2, mix_grid2,
                           joint_logp_entropy2, mix_points, mix_entropy_est,
                           teacher_kl2, HEAD_ORDER, MIX_HEADS2)
from kfarm.rl.torch_env import TorchVecEnv, U, NP, NC, NA, NI


def small_cfg(grid=10):
    return ModelConfig(arch="v2", embed_dim=32, depth=2, n_heads=4,
                       mixture_k=4, board_grid=grid)


def make_env(n=2, seed=0):
    return TorchVecEnv(n, device="cpu", reward_mode="margin_econ", seed=seed,
                       obs_mode="v2", compile_unit=False, compile_obs=False,
                       compile_step=False, market_mode="static")


# ------------------------------------------------------------- 1. mixture


def test_mixture_lo_hi():
    torch.manual_seed(0)
    B, k = 64, 4
    params = torch.randn(B, 3 * k)
    lo = torch.randint(1, 4, (B,))
    hi = lo + torch.randint(0, 20, (B,))
    smin, smax = -3.0, 3.5
    n = mix_sample2(params, lo, hi, k, smin, smax)
    assert (n >= lo).all() and (n <= hi).all()
    grid = mix_grid2(params, lo, hi, k, smin, smax, grid_max=30)
    p = grid.exp()
    # no mass outside [lo, hi]
    idx = torch.arange(31).view(1, -1)
    outside = (idx < lo.view(-1, 1)) | (idx > hi.view(-1, 1))
    assert p[outside].max() < 1e-6
    assert torch.allclose(p.sum(-1), torch.ones(B), atol=1e-4)
    # point-logp agrees with the grid at sampled counts
    lp_pt = mix_logp_at2(params, n, lo, hi, k, smin, smax)
    lp_gd = grid.gather(-1, n.unsqueeze(-1)).squeeze(-1)
    assert torch.allclose(lp_pt, lp_gd, atol=1e-4)
    # deterministic draw is in range too
    nd = mix_sample2(params, lo, hi, k, smin, smax, deterministic=True)
    assert (nd >= lo).all() and (nd <= hi).all()


# ---------------------------------------------------------- 2. translation


def test_translate_actions():
    R = 4
    a = {
        "unit_gate": torch.tensor([[0, 1, 1, 1]] * R),
        "unit_verb": torch.tensor([[spec.V_WATER, spec.V_FEED,
                                    spec.V_PLANT0, spec.V_PICKUP0 + 3]] * R),
        "unit_target": torch.tensor([[5, 7, 33, 60]] * R),
        "unit_amount": torch.tensor([[1, 1, 1, 9]] * R),
        "sell_gate": torch.tensor([[1, 0] + [0] * (NP - 2)] * R),
        "sell_amount": torch.tensor([[7, 5] + [0] * (NP - 2)] * R),
        "buy_gate": torch.zeros(R, 2, dtype=torch.long),
        "buy_amount": torch.ones(R, 2, dtype=torch.long),
        "seed_gate": torch.zeros(R, NC, dtype=torch.long),
        "seed_amount": torch.ones(R, NC, dtype=torch.long),
        "animal_gate": torch.zeros(R, NA, dtype=torch.long),
        "animal_amount": torch.ones(R, NA, dtype=torch.long),
        "hire": torch.zeros(R, 1, dtype=torch.long),
        "land_stage": torch.zeros(R, 1, dtype=torch.long),
    }
    # unit 1 stands on its target, units 2/3 do not; pad slots
    unit_tile = torch.full((R, U), spec.NULL_POS, dtype=torch.long)
    unit_tile[:, 0] = 5
    unit_tile[:, 1] = 7
    unit_tile[:, 2] = 12
    unit_tile[:, 3] = 60
    # pad the 4-slot toy to U slots
    for k in ("unit_gate", "unit_verb", "unit_target", "unit_amount"):
        a[k] = torch.cat([a[k], torch.zeros(R, U - 4, dtype=torch.long)], 1)
    old = spec.translate_actions(a, unit_tile)
    assert old["land"][0, 0] == 0                        # stage 0 = no order
    a2 = dict(a)
    a2["land_stage"] = torch.full((R, 1), 3, dtype=torch.long)
    assert spec.translate_actions(a2, unit_tile)["land"][0, 0] == 1
    assert old["unit_op"][0, 0] == spec.OP_PASS          # gate off
    assert old["unit_op"][0, 1] == spec.V_FEED + spec.VERB0   # on target
    assert old["unit_op"][0, 2] == spec._GOTO            # walking
    assert old["unit_op"][0, 3] == spec.V_PICKUP0 + 3 + spec.VERB0
    assert old["unit_qty"][0, 3] == 9
    assert old["sell"][0, 0] == 7                        # gated on
    assert old["sell"][0, 1] == 0                        # gated off
    assert (old["buy_seed"][0] == 0).all()


# --------------------------------------------------------------- 3. masks


def test_masks_fresh_env():
    env = make_env()
    m = spec.compute_masks2_t(env)
    R = 2 * env.N
    assert m["tile_verb"].shape == (R, spec.N_VERBS, 100)
    assert m["unit_verb"].shape == (R, U, spec.N_VERBS)
    seeds = env.seeds.reshape(R, NC)
    for c in range(NC):
        legal = m["tile_verb"][:, spec.V_PLANT0 + c].any(-1)
        assert torch.equal(legal, seeds[:, c] > 0)
    # PICKUP legal iff the shed holds the item
    shed = env.shed.reshape(R, NI)
    for i in range(NI):
        legal = m["tile_verb"][:, spec.V_PICKUP0 + i].any(-1)
        assert torch.equal(legal, shed[:, i] > 0)
    # fresh farm: no animals -> FEED/CARE/COLLECT illegal everywhere
    for v in (spec.V_FEED, spec.V_CARE, spec.V_COLLECT_FERT):
        assert not m["tile_verb"][:, v].any()
    # only the farmer is active on turn 0
    assert m["unit_verb"][:, 1:].sum() == 0


# ------------------------------------------------- 4/5. env loop + logp


@pytest.mark.parametrize("grid", [10, 5])
def test_act_step_and_logp_consistency(grid):
    torch.manual_seed(0)
    env = make_env()
    net = KfarmNet2(small_cfg(grid))
    net.eval()
    obs, masks = env._observe()
    stored = []
    with torch.no_grad():
        for t in range(24):
            out = net.act(obs, masks)
            stored.append((
                {k: v.clone() for k, v in obs.items()},
                {k: v.clone() for k, v in masks.items()},
                {k: out.actions[k].clone() for k in spec.ACTION_SPEC2},
                {k: v.clone() for k, v in out.used.items()},
                out.logp.clone()))
            obs, masks, rew, dones, _ = env.step(out.actions)
    with torch.no_grad():
        for obs_t, masks_t, act_t, used_t, lp_t in stored:
            lp, ent, value, margin, grids = net.evaluate_actions(
                obs_t, masks_t, act_t, used_t)
            assert torch.allclose(lp, lp_t, atol=1e-3), \
                f"collect/update logp mismatch: {(lp - lp_t).abs().max()}"
            assert torch.isfinite(ent).all()
            assert value.shape == lp.shape


def test_grounded_ops_legal():
    """Every translated op the env receives must be in the old vocabulary."""
    torch.manual_seed(1)
    env = make_env()
    net = KfarmNet2(small_cfg())
    net.eval()
    obs, masks = env._observe()
    with torch.no_grad():
        for t in range(30):
            out = net.act(obs, masks)
            op = out.actions["unit_op"]
            assert ((op >= 0) & (op < spec.N_OPS)).all()
            obs, masks, _, _, _ = env.step(out.actions)


# ------------------------------------------------------------- 6. leakage


@pytest.mark.parametrize("grid", [10, 5])
def test_no_private_leakage(grid):
    torch.manual_seed(2)
    env = make_env()
    net = KfarmNet2(small_cfg(grid))
    net.eval()
    obs, masks = env._observe()
    obs = {k: v.clone() for k, v in obs.items()}
    with torch.no_grad():
        base = net.act(obs, masks, deterministic=True)
        # perturb EVERY player-1 private input
        obs2 = {k: v.clone() for k, v in obs.items()}
        obs2["units"][:, 1] += torch.randn_like(obs2["units"][:, 1])
        obs2["readers"][:, 1] += torch.randn_like(obs2["readers"][:, 1])
        obs2["shed"][:, 1] += torch.randn_like(obs2["shed"][:, 1])
        obs2["unit_tile"][:, 1] = (obs2["unit_tile"][:, 1] + 3) % 100
        pert = net.act(obs2, masks, deterministic=True)
    p0 = torch.arange(0, 2 * env.N, 2)
    for k in spec.ACTION_SPEC2:
        assert torch.equal(base.actions[k][p0], pert.actions[k][p0]), \
            f"player-1 privates leaked into player-0 head {k}"
    assert torch.equal(base.logp[p0], pert.logp[p0])


if __name__ == "__main__":
    import sys
    pytest.main([__file__, "-v"] + sys.argv[1:])


# ------------------------------------------------ 7. sampled amount stats


def test_sampled_entropy_and_kl_estimators():
    torch.manual_seed(3)
    B, k = 256, 4
    smin, smax = -3.0, 3.5
    pt = torch.randn(B, 3 * k)
    ps = pt + 0.3 * torch.randn(B, 3 * k)
    lo = torch.ones(B, dtype=torch.long)
    hi = torch.randint(5, 101, (B,))
    grid_t = mix_grid2(pt, lo, hi, k, smin, smax, 100)
    grid_s = mix_grid2(ps, lo, hi, k, smin, smax, 100)
    p_t = grid_t.exp()
    ent_exact = -(p_t * grid_t.clamp_min(-1e9)).sum(-1)
    ent_est = mix_entropy_est(pt, lo, hi, k, smin, smax)
    # stratified Q=8 estimate: tight in the mean, bounded per-row
    assert (ent_est - ent_exact).abs().mean() < 0.25
    assert abs(ent_est.mean() - ent_exact.mean()) < 0.1
    kl_exact = (p_t * (grid_t.clamp_min(-1e9) - grid_s.clamp_min(-1e9))).sum(-1)
    q = mix_points(pt, lo.float(), hi.float(), k, smin, smax)
    t_qlp = mix_logp_at2(pt.unsqueeze(-2), q, lo.unsqueeze(-1),
                         hi.unsqueeze(-1), k, smin, smax)
    s_qlp = mix_logp_at2(ps.unsqueeze(-2), q, lo.unsqueeze(-1),
                         hi.unsqueeze(-1), k, smin, smax)
    kl_est = (t_qlp - s_qlp).mean(-1)
    # self-KL is exactly zero by construction
    assert (t_qlp - t_qlp).abs().max() == 0
    # estimate tracks exact KL in the mean and correlates per-row
    assert abs(kl_est.mean() - kl_exact.mean()) < 0.1
    cc = torch.corrcoef(torch.stack([kl_est, kl_exact]))[0, 1]
    assert cc > 0.9, f"KL estimator decorrelated: {cc}"


def test_sampled_mode_end_to_end():
    torch.manual_seed(4)
    env = make_env()
    cfg = small_cfg(5)
    cfg.amount_stats = "sampled"
    net = KfarmNet2(cfg)
    net.eval()
    obs, masks = env._observe()
    with torch.no_grad():
        for t in range(12):
            out = net.act(obs, masks)
            lp, ent, value, margin, grids = net.evaluate_actions(
                {k: v.clone() for k, v in obs.items()},
                {k: v.clone() for k, v in masks.items()},
                {k: out.actions[k] for k in spec.ACTION_SPEC2}, out.used)
            assert torch.allclose(lp, out.logp, atol=1e-3),                 f"sampled-mode logp mismatch {(lp - out.logp).abs().max()}"
            assert torch.isfinite(ent).all()
            # teacher-KL of the net against itself must be ~0
            kl = teacher_kl2(grids, grids, out.used, sampled=True,
                             mix_k=cfg.mixture_k, smin=cfg.sell_log_scale_min,
                             smax=cfg.sell_log_scale_max)
            assert kl.abs().max() < 1e-4, f"self-KL nonzero: {kl.abs().max()}"
            obs, masks, *_ = env.step(out.actions)

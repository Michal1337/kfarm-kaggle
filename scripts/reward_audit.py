"""Reward audit on the PRODUCTION env settings: the properties the recipe
relies on, checked over full staggered episodes with a real policy.

  1. zero-sum: r[:,0] == -r[:,1] on every step (gap reward, beta 0)
  2. telescoping: per env, the reward summed over an episode equals the
     terminal gap potential symlog((money0-money1)/1000) EXACTLY, i.e. the
     dense shaping cancels and the episode is scored on final money only
  3. terminal = money: unsold stock, land, animals count for nothing at the
     bell (the terminal potential is money, not phi)
  4. reset is clean: the first reward after a reset is small (no jump from
     a stale potential) and the potential restarts at 0 (equal start money)
  5. no NaN/inf ever; the sign term is 0 when sign_coef is 0

Runs the env exactly as ppo.py builds it from a config (same kwargs).
Usage: reward_audit.py --config configs/bc6_ch8.yaml --weights runs/x.pt [--envs 60] [--steps 1500]
"""
import argparse
import inspect
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch

from kfarm.rl.config import TrainConfig
from kfarm.rl.net import KfarmNet2, model_cfg_of
from kfarm.rl.torch_env import TorchVecEnv


def build_env(cfg, n):
    """The trainer's env construction, kwarg for kwarg (ppo.py), on CPU."""
    e = cfg.env
    kw = dict(reward_mode=e.reward_mode, seed=e.seed0, obs_mode="v2",
              econ_melt_turns=e.econ_melt_turns, margin_econ_beta=e.margin_econ_beta,
              margin_econ_gap_coef=e.margin_econ_gap_coef, margin_econ_own_src=e.margin_econ_own_src,
              margin_econ_own_pot=e.margin_econ_own_pot or None, value_land=e.value_land,
              margin_econ_symlog=e.margin_econ_symlog, margin_econ_pot=e.margin_econ_pot,
              margin_econ_cap=e.margin_econ_cap, ref_state_bank=e.ref_state_bank or None,
              ref_state_frac=e.ref_state_frac, phi_liquid=e.phi_liquid,
              start_endowment_frac=e.start_endowment_frac, start_endowment_animals=e.start_endowment_animals,
              start_endowment_quads=e.start_endowment_quads, start_endowment_wheat=e.start_endowment_wheat,
              start_endowment_money=getattr(e, "start_endowment_money", 0),
              phi_stream_beta=getattr(e, "phi_stream_beta", 0.0), phi_tile_discount=getattr(e, "phi_tile_discount", 1.0),
              phi_stream_tiers=getattr(e, "phi_stream_tiers", False), phi_stream_max=getattr(e, "phi_stream_max", False),
              phi_manure_beta=getattr(e, "phi_manure_beta", 0.0),
              phi_crop_streams=getattr(e, "phi_crop_streams", False), phi_crop_oneshot_max=getattr(e, "phi_crop_oneshot_max", False),
              phi_crop_recur_max=getattr(e, "phi_crop_recur_max", False), phi_first_cycle_fix=getattr(e, "phi_first_cycle_fix", False),
              phi_goods_only=getattr(e, "phi_goods_only", False),
              phi_animal_produce_only=getattr(e, "phi_animal_produce_only", False),
              phi_crop_produce_only=getattr(e, "phi_crop_produce_only", False), phi_terminal_zero=getattr(e, "phi_terminal_zero", False),
              econ_melt_exp=getattr(e, "econ_melt_exp", 1.0), margin_econ_sign_coef=e.margin_econ_sign_coef,
              opp_sell_feat=getattr(e, "opp_sell_feat", True), track_visible_cap=getattr(e, "track_visible_cap", True),
              mask_shed_room=getattr(e, "mask_shed_room", True), legality_masks=getattr(e, "legality_masks", True),
              market_mode=e.market_mode, compile_unit=False, compile_obs=False, compile_step=False,
              env_graphs=False, stagger=e.stagger)
    sig = inspect.signature(TorchVecEnv.__init__).parameters
    kw = {k: v for k, v in kw.items() if k in sig}
    return TorchVecEnv(n, device="cpu", **kw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--envs", type=int, default=60)
    ap.add_argument("--steps", type=int, default=1500)
    a = ap.parse_args()
    cfg = TrainConfig.from_yaml(a.config)
    env = build_env(cfg, a.envs)
    ck = torch.load(a.weights, map_location="cpu", weights_only=False)
    st = {k[10:] if k.startswith("_orig_mod.") else k: v for k, v in ck["model"].items()}
    net = KfarmNet2(model_cfg_of(ck, st, cfg.model, tag="policy")); net.load_state_dict(st, strict=True); net.eval()
    e = cfg.env
    print("env: reward=%s gap_coef=%s beta=%s sign_coef=%s pot=%s stagger=%s value_land=%s"
          % (e.reward_mode, e.margin_econ_gap_coef, e.margin_econ_beta, e.margin_econ_sign_coef, e.margin_econ_pot, e.stagger, e.value_land))
    N = a.envs
    obs, masks = env.reset()
    acc = torch.zeros(N)                    # reward summed since the env's last reset (seat 0)
    just_reset = torch.ones(N, dtype=torch.bool)
    n_term = 0; worst_tele = 0.0; worst_zero = 0.0; worst_first = 0.0; nonzero_sign = 0; n_steps = 0
    tele_examples = []
    with torch.no_grad():
        for t in range(a.steps):
            out = net.act(obs, masks, deterministic=False)
            obs, masks, r, d, info = env.step(out.actions)
            r = r.view(N, 2); d = d.reshape(N, 2)[:, 0]          # rows are (env, seat)
            assert torch.isfinite(r).all(), "non-finite reward at step %d" % t
            n_steps += 1
            # 1. zero-sum
            worst_zero = max(worst_zero, float((r[:, 0] + r[:, 1]).abs().max()))
            # 4. first reward after a reset should be tiny (the potential restarted at 0)
            if just_reset.any():
                worst_first = max(worst_first, float(r[just_reset, 0].abs().max()))
            just_reset = torch.zeros(N, dtype=torch.bool)
            acc += r[:, 0]
            # 2/3. at a terminal: sum == symlog(final money gap / 1000) exactly
            done = d.bool()
            if done.any():
                # the env has already reset inside step(): the FINAL money of
                # the finished games is in the terminal info, keyed by env_idx
                fm = info["money"].reshape(-1, 2).float()
                eidx = info["env_idx"].reshape(-1).tolist()
                final = {e_: (float(fm[j, 0]), float(fm[j, 1])) for j, e_ in enumerate(eidx)}
                for i in done.nonzero(as_tuple=True)[0].tolist():
                    m0i, m1i = final[i]
                    gap = (m0i - m1i) / 1000.0
                    target = math.copysign(math.log1p(abs(gap)), gap) * e.margin_econ_gap_coef
                    err = abs(float(acc[i]) - target)
                    if err > worst_tele:
                        worst_tele = err; tele_examples = [(t, i, float(acc[i]), target, m0i, m1i)]
                    n_term += 1
                # the env resets these itself; our accumulator restarts
                acc[done] = 0.0
                just_reset = done.clone()
    print("steps %d, envs %d, terminals seen %d" % (n_steps, N, n_term))
    print("1. zero-sum:      max |r0 + r1| over all steps            = %.2e" % worst_zero)
    print("2. telescoping:   max |sum(r) - symlog(final gap/1000)|    = %.2e   (must be ~0: the episode is scored on final MONEY only)" % worst_tele)
    if tele_examples:
        t, i, s, tg, m0, m1 = tele_examples[0]
        print("   worst case: step %d env %d  sum %.6f  target %.6f  money %d vs %d" % (t, i, s, tg, m0, m1))
    print("3. terminal=money: implied by 2 (target uses money, not phi)")
    print("4. reset clean:    max |first reward after a reset|          = %.4f   (a stale potential would show as ~log1p(gap))" % worst_first)
    print("5. finite: yes;    sign_coef=%s so no terminal sign term" % e.margin_econ_sign_coef)
    ok = worst_zero < 1e-5 and worst_tele < 1e-3 and worst_first < 0.2
    print("VERDICT:", "PASS" if ok else "FAIL")


if __name__ == "__main__":
    main()

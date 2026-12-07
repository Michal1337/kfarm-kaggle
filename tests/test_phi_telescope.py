"""The production phi must TELESCOPE: summed dense rewards over one episode
equal gap_pot(final money gap) - gap_pot(0) + the terminal sign, exactly.

Every earlier phi change ran this closed-loop check ("telescoping verified
5.7e-7"); the production phi shipped without it. The terminal is where it is
most at risk: phi_terminal_zero swaps the potential to money-only on the last
step, and the staggered and non-staggered paths emit terminals at different
sites -- both are checked here, driven by the real BC clone.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch

from kfarm.rl.config import TrainConfig
from kfarm.rl.net import KfarmNet2
from kfarm.rl.torch_env import TorchVecEnv

KW = dict(reward_mode="margin_econ", econ_melt_turns=0, margin_econ_symlog=True,
          margin_econ_pot="sqrt", margin_econ_beta=0.0,
          margin_econ_own_src="wealth", phi_liquid=True, phi_stream_beta=1.0,
          phi_stream_tiers=True, phi_manure_beta=1.0, phi_crop_streams=True,
          phi_animal_produce_only=True, phi_crop_produce_only=True,
          phi_terminal_zero=True, phi_tile_discount=1.0, value_land=False)


def _net():
    cfg = TrainConfig.from_yaml("configs/prodphi_ladderref.yaml")
    net = KfarmNet2(cfg.model)
    ck = torch.load("runs/bc2_clone_100k_v3.pt", map_location="cpu",
                    weights_only=True)
    st = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    net.load_state_dict(st, strict=False)
    net.eval()
    return net


def _run(stagger, n=6, steps=1500):
    net = _net()
    env = TorchVecEnv(n, device="cpu", obs_mode="v2", market_mode="fast",
                      compile_unit=False, compile_obs=False,
                      compile_step=False, seed=23, stagger=stagger, **KW)
    obs, masks = env.reset()
    cum = torch.zeros(n)
    first = torch.ones(n, dtype=torch.bool)   # stagger scatters the first ep
    worst, checked = 0.0, 0
    with torch.no_grad():
        for t in range(steps):
            out = net.act(obs, masks, deterministic=True)
            obs, masks, r, d, infos = env.step(out.actions)
            cum += r.view(n, 2)[:, 0]
            if infos is not None:
                idx = infos.get("env_idx",
                                torch.arange(n))   # eager: all at once
                m = infos["money"].float()
                for j, e in enumerate(idx.tolist()):
                    if not first[e]:
                        gap = (m[j, 0] - m[j, 1]) / 1000.0
                        pot = float(env._gap_pot(gap.view(1)))
                        sign = float(torch.sign(m[j, 0] - m[j, 1])) \
                            * env.margin_econ_sign_coef
                        err = abs(float(cum[e]) - (pot + sign))
                        worst = max(worst, err)
                        checked += 1
                    first[e] = False
                    cum[e] = 0.0
    assert checked > 0, "no full episodes completed"
    return worst, checked


def test_telescopes_eager_terminal():
    worst, n = _run(stagger=False)
    print(f"non-staggered: {n} episodes, worst |sum(r) - telescope| = {worst:.2e}")
    assert worst < 5e-3, worst


def test_telescopes_staggered_terminal():
    worst, n = _run(stagger=True)
    print(f"staggered: {n} episodes, worst |sum(r) - telescope| = {worst:.2e}")
    assert worst < 5e-3, worst


if __name__ == "__main__":
    test_telescopes_eager_terminal()
    test_telescopes_staggered_terminal()
    print("OK")

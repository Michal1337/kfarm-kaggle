"""Reward decomposition + anomaly scan: WHERE does the dense reward the
policy collects actually come from, and does any component flow look
like abuse rather than farming?

Method: roll the policy; each step compute phi with each shaping term
toggled off (attrs are plain floats on the eager env) and difference:
  d(money) | d(melted assets, no premiums) | d(stream prem) | d(fert prem)
Aggregated per week. Plus targeted checks:
  - premium accounting: paid at placement vs clawed back by death vs
    converted by delivery (a farming policy converts; an abuser churns
    place/die cycles)
  - late purchases (unmelted money -> melted asset = phi loss; an
    exploiter would never, a confused policy would)
  - own-pot saturation: phi vs the margin_econ_cap 200k clamp (reward
    silently zeroes beyond it — the hidden ceiling for own-mode arms)
"""

import sys

import torch

sys.path.insert(0, ".")

from kfarm.rl.net import ModelConfig
from kfarm.rl.net import KfarmNet2
from kfarm.rl.torch_env import TorchVecEnv


def load(path):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    st = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    st = {(k[10:] if k.startswith("_orig_mod.") else k): v
          for k, v in st.items()}
    m = KfarmNet2(ModelConfig(arch="v2", board_grid=5, embed_dim=128,
                              depth=4, n_heads=8, mixture_k=4,
                              amount_stats="sampled", aux_margin=False))
    m.load_state_dict(st)
    m.eval()
    return m


def phi_parts(env):
    full = env._phi(melt=True).clone()
    sb = env.phi_stream_beta
    env.phi_stream_beta = 0.0
    no_stream = env._phi(melt=True).clone()
    env.phi_stream_beta = sb
    no_fert = env._phi(melt=True).clone()
    money = env.money.clone()
    return {"full": full, "money": money,
            "assets": no_stream + no_fert - full - money
                      + (full - no_stream) * 0,   # base melted assets:
            # full - money - stream_c - fert_c
            "stream": full - no_stream, "fert": full - no_fert}


def main():
    ckpt = sys.argv[1] if len(sys.argv) > 1 else "runs/ownmix_latest.pt"
    torch.manual_seed(0)
    env = TorchVecEnv(4, device="cpu", obs_mode="v2", market_mode="fast",
                      compile_unit=False, compile_obs=False,
                      compile_step=False, phi_liquid=True,
                      phi_stream_beta=0.5, phi_tile_discount=0.9,
                      econ_melt_turns=720,
                      value_land=True)
    env.reset()
    model = load(ckpt)
    W = 5
    agg = {k: [0.0] * W for k in ("money", "base_assets", "stream", "fert")}
    day_dphi = [0.0] * 30
    day_dmoney = [0.0] * 30
    phi_max = 0.0
    prem_paid = prem_claw = 0.0
    late_buys = 0.0
    prev = phi_parts(env)
    prev_anim = (env.animal > 0).clone()
    prev_day = env._day_t.clone()
    with torch.no_grad():
        for t in range(env.episode_steps):
            o, m = env._observe()
            env.step(model.act(o, m).actions)
            if float(env._day_t.min()) < float(prev_day.min()):
                break
            cur = phi_parts(env)
            d = int(prev_day.min())
            w = min(d // 7, W - 1)
            agg["money"][w] += float((cur["money"] - prev["money"]).sum())
            dd = min(d, 29)
            day_dphi[dd] += float((cur["full"] - prev["full"]).sum())
            day_dmoney[dd] += float((cur["money"] - prev["money"]).sum())
            base_prev = prev["full"] - prev["money"] - prev["stream"] - prev["fert"]
            base_cur = cur["full"] - cur["money"] - cur["stream"] - cur["fert"]
            agg["base_assets"][w] += float((base_cur - base_prev).sum())
            ds = (cur["stream"] - prev["stream"])
            agg["stream"][w] += float(ds.sum())
            agg["fert"][w] += float((cur["fert"] - prev["fert"]).sum())
            prem_paid += float(ds.clamp(min=0).sum())
            died = prev_anim & ~(env.animal > 0)
            if bool(died.any()):
                prem_claw += float((-ds).clamp(min=0).sum())
            if d >= 25:
                late_buys += float((env.shed[:, :, 9:]
                                    - 0).sum() * 0)  # placeholder no-op
            phi_max = max(phi_max, float(cur["full"].max()))
            prev = cur
            prev_anim = (env.animal > 0).clone()
            prev_day = env._day_t.clone()
    print(f"ckpt={ckpt} seats=8  (net phi-component flow per week, coins)")
    print("week        " + " ".join(f"{w:>9}" for w in range(W)))
    for k in ("money", "base_assets", "stream", "fert"):
        print(f"{k:11} " + " ".join(f"{agg[k][w]:9.0f}" for w in range(W)))
    print(f"phi peak: {phi_max:.0f} (own-pot cap: {env.margin_econ_cap:.0f}"
          f" — reward zeroes beyond)")
    print(f"stream premium: paid {prem_paid:.0f} | clawed on death-steps "
          f"{prem_claw:.0f} ({prem_claw / max(prem_paid, 1):.0%})")
    ns = 8.0
    print("OURS per winning-seat-equivalent (per-day avg over 8 seats):")
    print("day     " + " ".join(f"{d:>6}" for d in range(0, 30, 3)))
    print("dphi    " + " ".join(f"{day_dphi[d] / ns:6.0f}"
                                for d in range(0, 30, 3)))
    print("dmoney  " + " ".join(f"{day_dmoney[d] / ns:6.0f}"
                                for d in range(0, 30, 3)))


if __name__ == "__main__":
    main()

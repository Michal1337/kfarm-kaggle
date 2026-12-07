"""Why is the 3rd quadrant never bought? Two direct measurements:

1. The land head's actual masked probability of the buy option, split by
   owned quads (stage 1 at quads=1 is the learned-working contrast; stage
   2 at quads=2 is the refused one), sampled over a full policy rollout.
2. The instant dense-reward consequence of the purchase itself under
   value_land x melt: buy at day d => money -price (unmelted) but asset
   +price*mw(d) => instant phi hit -(1-mw(d))*price, BEFORE any enabled
   production exists (which is NPV-invisible). Printed per day for both
   linear and convex melt.
"""

import sys

import torch

sys.path.insert(0, ".")

from kfarm.rl.net import ModelConfig
from kfarm.rl.net import KfarmNet2, masked_categorical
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


def main():
    ckpt = sys.argv[1] if len(sys.argv) > 1 else "runs/ownmix_latest.pt"
    torch.manual_seed(0)
    env = TorchVecEnv(4, device="cpu", obs_mode="v2", market_mode="fast",
                      compile_unit=False, compile_obs=False,
                      compile_step=False)
    env.reset()
    model = load(ckpt)
    p_by_stage = {1: [], 2: [], 3: []}
    logit_by_stage = {1: [], 2: [], 3: []}
    # LAND IS A ONE-OFF DECISION: the mean P over states understates it.
    # What matters is whether the policy EVER fires -- the max over
    # states, and the episode-cumulative P(at least one buy) =
    # 1 - prod(1 - p_t) accumulated per seat-row in log space.
    rows = env.N * 2
    log_no = {s: torch.zeros(rows, dtype=torch.float64) for s in (1, 2, 3)}
    prev_day = env._day_t.clone()
    with torch.no_grad():
        for t in range(env.episode_steps):
            o, m = env._observe()
            tiles_r, us, fs, a_s, hl, val_h = model._streams(o)
            lp = masked_categorical(model.head_land(hl), m["land"])
            p = lp.exp()                                   # [rows, 4]
            raw = model.head_land(hl)
            q = env.quads.reshape(-1)
            for s in (1, 2, 3):
                sel = (q == s)
                if bool(sel.any()):
                    p_by_stage[s] += p[sel, s].tolist()
                    logit_by_stage[s] += (raw[sel, s]
                                          - raw[sel, 0]).tolist()
                    lp_no = torch.log1p(-p[:, s].double().clamp(max=1 - 1e-12))
                    log_no[s] += torch.where(sel, lp_no,
                                             torch.zeros_like(lp_no))
            env.step(model.act(o, m).actions)
            if float(env._day_t.min()) < float(prev_day.min()):
                break
            prev_day = env._day_t.clone()

    print(f"ckpt={ckpt}")
    for s in (1, 2, 3):
        v = p_by_stage[s]
        lg = logit_by_stage[s]
        if v:
            t_ = torch.tensor(v)
            cum = (1.0 - log_no[s].exp())          # per seat-row
            print(f"stage {s} (at quads={s}): n={len(v)}  P(buy) mean="
                  f"{t_.mean():.5f}  p95={t_.quantile(0.95):.5f}  "
                  f"MAX={t_.max():.4f}  greedy-buy states="
                  f"{int((t_ > 0.5).sum())}\n"
                  f"           logit(buy-no) mean={torch.tensor(lg).mean():+.2f}"
                  f" max={torch.tensor(lg).max():+.2f}  |  EPISODE "
                  f"P(>=1 buy): mean={cum.mean():.3f} max={cum.max():.3f}")
        else:
            print(f"stage {s}: no states visited")
    print("\ninstant phi hit of buying quad 3 (price 2000) by day:")
    print("day        5     8    11    14    17    20    23")
    for name, e in (("linear", 1.0), ("exp0.5", 0.5)):
        row = []
        for d in (5, 8, 11, 14, 17, 20, 23):
            mw = ((720 - d * 24) / 720) ** e
            row.append(f"{-(1 - mw) * 2000:5.0f}")
        print(f"{name:7} " + " ".join(row))


if __name__ == "__main__":
    main()

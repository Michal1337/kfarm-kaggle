"""Quads distribution + land-buy timing: is quads TRULY pinned at 2, or
does the batch mean hide a 3-quad tail? Rolls a checkpoint, records每 the
end-of-game quads histogram and the day of every executed land unlock."""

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


def main():
    ckpt = sys.argv[1] if len(sys.argv) > 1 else "runs/ownmix_latest.pt"
    torch.manual_seed(0)
    env = TorchVecEnv(6, device="cpu", obs_mode="v2", market_mode="fast",
                      compile_unit=False, compile_obs=False,
                      compile_step=False)
    env.reset()
    model = load(ckpt)
    unlock_days = []
    pre_q = env.quads.clone()
    pre_day = env._day_t.clone()
    with torch.no_grad():
        for t in range(env.episode_steps):
            o, m = env._observe()
            env.step(model.act(o, m).actions)
            if float(env._day_t.min()) < float(pre_day.min()):
                break
            up = (env.quads - pre_q).clamp(min=0)
            for d in env._day_t[(up.sum(1) > 0)].tolist():
                unlock_days += [int(d)] * int(up.sum())
            pre_q = env.quads.clone()
            pre_day = env._day_t.clone()
    q = pre_q.reshape(-1).tolist()
    hist = {k: q.count(k) for k in sorted(set(q))}
    print(f"ckpt={ckpt} seats={len(q)}")
    print(f"END QUADS histogram: {hist}")
    if unlock_days:
        wk = [sum(1 for d in unlock_days if w * 7 <= d < (w + 1) * 7)
              for w in range(5)]
        print(f"UNLOCKS: {len(unlock_days)} total | by week {wk}")
    else:
        print("UNLOCKS: none observed")


if __name__ == "__main__":
    main()

"""Endgame audit: when does the policy stop working, and does the
shutdown leave money on the table?

Rolls a checkpoint and instruments the final days: per-day feed rate,
death timing, money earned, sell activity, and the value still sitting
unsold (shed + carried + tile yield, at quotes) at the bell. The melt
MEANS to cause a shutdown at the very end; the question is whether it
fires days early (lost final deliveries, unsold stock)."""

import sys

import torch

sys.path.insert(0, ".")

from kfarm.rl import spec
from kfarm.rl.net import ModelConfig
from kfarm.rl.net import KfarmNet2
from kfarm.rl.torch_env import TorchVecEnv, K_PLANT

NP = len(spec.PRODUCT_LIST)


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
    D = 30
    fed = [0.0] * D
    adays = [0.0] * D
    deaths = [0.0] * D
    dmoney = [0.0] * D
    sells = [0.0] * D
    prev_money = env.money.clone()
    prev_anim = (env.animal > 0).clone()
    prev_shed = env.shed[:, :, :NP].clone()
    prev_day = env._day_t.clone()
    with torch.no_grad():
        for t in range(env.episode_steps):
            o, m = env._observe()
            pre_tend = env.tended.clone()
            pre_anim = (env.animal > 0).clone()
            env.step(model.act(o, m).actions)
            if float(env._day_t.min()) < float(prev_day.min()):
                break
            d = int(prev_day.min())
            dmoney[d] += float((env.money - prev_money).sum())
            sells[d] += float((prev_shed - env.shed[:, :, :NP])
                              .clamp(min=0).sum())
            rolled = int(env._day_t.min()) > d
            if rolled:
                adays[d] += float(pre_anim.sum())
                fed[d] += float((pre_anim & pre_tend).sum())
                deaths[d] += float((pre_anim & ~(env.animal > 0)).sum())
            prev_money = env.money.clone()
            prev_shed = env.shed[:, :, :NP].clone()
            prev_day = env._day_t.clone()
    # unsold value at the bell, quote-priced
    px = env.prices().to(torch.float64)
    unsold = float(((env.shed[:, :, :NP].to(torch.float64)
                     + env.uinv[:, :, :, :NP].sum(2)) * px.unsqueeze(1)).sum())
    tile_y = float(env.yieldu[(env.kind == K_PLANT) | (env.animal > 0)].sum())
    print(f"ckpt={ckpt} seats=12")
    print("day     " + " ".join(f"{d:>5}" for d in range(22, 30)))
    print("fed%    " + " ".join(
        f"{(fed[d] / adays[d] if adays[d] else 0):5.0%}"
        for d in range(22, 30)))
    print("animals " + " ".join(f"{adays[d]:5.0f}" for d in range(22, 30)))
    print("deaths  " + " ".join(f"{deaths[d]:5.0f}" for d in range(22, 30)))
    print("d.money " + " ".join(f"{dmoney[d]:5.0f}" for d in range(22, 30)))
    print("sold.u  " + " ".join(f"{sells[d]:5.0f}" for d in range(22, 30)))
    print(f"UNSOLD at bell (quotes): {unsold:.0f} coins | tile yield "
          f"stranded: {tile_y:.0f} units")


if __name__ == "__main__":
    main()

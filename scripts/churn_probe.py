"""Trade-flow audit: is a policy buying and reselling market goods?

Rolls a checkpoint and accounts, per buyable product (WHEAT, FERTILIZER),
the executed unit flows from state diffs:
  bought  = increases of a seat's shed+carried holding (with ~no animals,
            fert cannot be collected, so fert increases == market buys;
            wheat increases also include harvests -> reported separately)
  spent   = fert consumed by FERTILIZE (counted via fertilized_until
            newly set on plant tiles)
  sold    = decreases minus spent
plus money-flow estimates at the standing quote (approximate: actual
walks pay less), harvest volume, and end money. Run under BOTH
market_mode static (training conditions) and fast (engine-exact) to
separate learned behavior from torch-market artifacts.
"""

import argparse
import sys

import torch

sys.path.insert(0, ".")

from kfarm.rl import spec
from kfarm.rl.net import ModelConfig
from kfarm.rl.torch_env import TorchVecEnv, K_PLANT

NP = len(spec.PRODUCT_LIST)
WHEAT = spec.PRODUCT_LIST.index("WHEAT")
FERT = spec.PRODUCT_LIST.index("FERTILIZER")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--envs", type=int, default=8)
    ap.add_argument("--market", default="static")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--frac", type=float, default=0.0)
    ap.add_argument("--animals", type=int, default=0)
    ap.add_argument("--quads", type=int, default=0)
    ap.add_argument("--wheat", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    state = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    state = {(k[len("_orig_mod."):] if k.startswith("_orig_mod.") else k): v
             for k, v in state.items()}
    from kfarm.rl.net import KfarmNet2
    model = KfarmNet2(ModelConfig(arch="v2", board_grid=5, embed_dim=128,
                                  depth=4, n_heads=8, mixture_k=4,
                                  amount_stats="sampled", aux_margin=False))
    model.load_state_dict(state)
    model.eval()

    env = TorchVecEnv(args.envs, device="cpu", obs_mode="v2",
                      market_mode=args.market, compile_unit=False,
                      compile_obs=False, compile_step=False,
                      start_endowment_frac=args.frac,
                      start_endowment_animals=args.animals,
                      start_endowment_quads=args.quads,
                      start_endowment_wheat=args.wheat)
    env.reset()
    N = args.envs

    def hold():
        return (env.shed[:, :, :NP] + env.uinv[:, :, :, :NP].sum(2)).clone()

    c = {k: 0.0 for k in ("fert_buy", "fert_out", "fert_used", "wheat_up",
                          "wheat_down", "fert_buy_cost", "fert_sell_rev",
                          "harv")}
    pre_h = hold()
    pre_fu = env.fert_until.clone()
    pre_y = env.yieldu.clone()
    end_money = None

    with torch.no_grad():
        for t in range(env.episode_steps):
            o, m = env._observe()
            out = model.act(o, m)
            px = env.prices().clone()                       # [N,NP] quotes
            money_pre = env.money.clone()
            day_pre = env._day_t.clone()      # was never assigned: NameError on any day rollover
            env.step(out.actions)
            h = hold()
            if float(env._day_t.min()) < 0 or t == env.episode_steps - 1 \
                    or (t > 0 and float((env._day_t - day_pre).min()) < 0):
                end_money = money_pre
                break
            d = h - pre_h
            fu_new = (env.fert_until > pre_fu) & (pre_fu == -1)
            used = float(fu_new.sum())
            fb = d[:, :, FERT].clamp(min=0).sum()
            fdown = (-d[:, :, FERT]).clamp(min=0).sum()
            c["fert_buy"] += float(fb)
            c["fert_used"] += used
            c["fert_out"] += float(fdown)
            c["fert_buy_cost"] += float((d[:, :, FERT].clamp(min=0)
                                         * px[:, FERT].view(N, 1)).sum())
            c["fert_sell_rev"] += float(((-d[:, :, FERT]).clamp(min=0)
                                         * px[:, FERT].view(N, 1)).sum())
            c["wheat_up"] += float(d[:, :, WHEAT].clamp(min=0).sum())
            c["wheat_down"] += float((-d[:, :, WHEAT]).clamp(min=0).sum())
            c["harv"] += float((pre_y - env.yieldu).clamp(min=0)[
                (env.kind == K_PLANT)].sum())  # rough; harvest zeroes yield
            is_p = env.kind == K_PLANT
            if "crop_mix" not in c or not torch.is_tensor(c.get("crop_mix")):
                c["crop_mix"] = torch.zeros(len(spec.CROP_LIST))
            c["crop_mix"] += torch.bincount(
                env.crop[is_p].reshape(-1).clamp(min=0),
                minlength=len(spec.CROP_LIST)).float()[:len(spec.CROP_LIST)]
            pre_h = h
            pre_fu = env.fert_until.clone()
            pre_y = env.yieldu.clone()
            day_pre = env._day_t.clone()

    if end_money is None:
        end_money = env.money
    seats = N * 2
    fs = c["fert_out"] - c["fert_used"]
    print(f"market={args.market} ckpt={args.ckpt} seats={seats} (per-seat "
          f"per-episode averages)")
    print(f"FERT   bought: {c['fert_buy'] / seats:8.1f} units | sold: "
          f"{fs / seats:8.1f} | used on plants: {c['fert_used'] / seats:6.1f}")
    print(f"FERT   buy cost ~{c['fert_buy_cost'] / seats:8.0f} | sell rev "
          f"~{c['fert_sell_rev'] / seats:8.0f} | net "
          f"~{(c['fert_sell_rev'] - c['fert_buy_cost']) / seats:+8.0f} "
          f"(quote-priced, walks pay less)")
    print(f"WHEAT  holdings up: {c['wheat_up'] / seats:8.1f} (buys+harvest+"
          f"drops) | down: {c['wheat_down'] / seats:8.1f} (sells+seeds? no"
          f" — sells+feed)")
    print(f"MONEY  end mean: {float(end_money.mean()):8.0f} | end max: "
          f"{float(end_money.max()):8.0f}")
    # species mix of standing plants, time-averaged (drip-credit test)
    mix = c.get("crop_mix")
    if mix is not None and float(mix.sum()) > 0:
        tot = float(mix.sum())
        parts = ", ".join(f"{n} {float(mix[i]) / tot:.0%}"
                          for i, n in enumerate(spec.CROP_LIST))
        print(f"CROPS  plant-tile share: {parts}")


if __name__ == "__main__":
    main()

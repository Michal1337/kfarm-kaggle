"""Where does the money gap between two policies come from?

Plays A vs B (seats alternating, argmax, the roundrobin harness) and, by
wrapping the market resolver, records every executed sale per game, step,
seat and product: units (exact, from the shed delta inside the market call)
and revenue (exact per seat, from the sell-revenue counter; split across
products in proportion to the closed-form solo revenue S1[a+k]-S1[a] at the
pre-step inventory). Then decomposes:

  * final money = 3000 + sell revenue - spend, per side
  * per product: units, revenue, realized price per unit, the time-mean
    market price over the game, and their ratio (timing quality)
  * dump overlap: the share of a side's units sold in steps where the other
    side sold the SAME product, and the price captured in those steps vs
    the rest
  * when in the day each side sells (units by hour), and when in the game

Usage: sell_decompose.py --config cfg.yaml --a NAME=path --b NAME=path [--games 1024]
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch

from kfarm.rl import spec
from kfarm.rl.config import TrainConfig
from kfarm.rl.ppo import resolve_device
from kfarm.rl.torch_env import TorchVecEnv, NP
from roundrobin import load

PRODUCTS = spec.PRODUCT_LIST


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--games", type=int, default=1024)
    ap.add_argument("--seed0", type=int, default=555_000)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    cfg = TrainConfig.from_yaml(args.config)
    device = resolve_device(args.device or cfg.device)
    na, pa = args.a.split("=", 1)
    nb, pb = args.b.split("=", 1)
    nets = {na: load(pa, cfg, device), nb: load(pb, cfg, device)}
    G = args.games
    env = TorchVecEnv(G, device=device, reward_mode="margin_econ", seed=args.seed0,
                      obs_mode="v2", market_mode="fast", compile_step=False, stagger=False)
    a_seat = torch.tensor([i % 2 for i in range(G)], device=device)
    ar = torch.arange(G, device=device)
    row_is_a = torch.zeros(2 * G, dtype=torch.bool, device=device)
    row_is_a[2 * ar + a_seat] = True
    T = env.episode_steps
    S1, tab_lo = env.S1, env.tab_lo
    price_tab = env.price_tab.to(torch.float64)

    # ---- per-(side, product) accumulators; side 0 = A, side 1 = B ----
    units = torch.zeros(2, NP, dtype=torch.float64, device=device)
    rev = torch.zeros(2, NP, dtype=torch.float64, device=device)
    units_ov = torch.zeros(2, NP, dtype=torch.float64, device=device)   # both sides sold p this step
    rev_ov = torch.zeros(2, NP, dtype=torch.float64, device=device)
    units_hr = torch.zeros(2, 24, dtype=torch.float64, device=device)
    rev_hr = torch.zeros(2, 24, dtype=torch.float64, device=device)
    units_day = torch.zeros(2, 30, dtype=torch.float64, device=device)
    rev_day = torch.zeros(2, 30, dtype=torch.float64, device=device)
    price_time = torch.zeros(NP, dtype=torch.float64, device=device)      # sum over steps and games of the market price
    n_price = 0
    cur = {"t": 0}

    def to_sides(x):
        """[G, 2, ...] indexed by seat -> [G, 2, ...] indexed by side (A first)."""
        return torch.stack([x[ar, a_seat], x[ar, 1 - a_seat]], dim=1)

    orig = env._process_market

    def wrapped(otype, oitem, oqty):
        nonlocal n_price
        shed0 = env.shed[:, :, :NP].clone()
        rev0 = env.stat_sell_rev.clone()
        g0 = (env.minv - tab_lo).clamp(0, S1.shape[1] - 2)                 # [G, NP] grid index
        r = orig(otype, oitem, oqty)
        sold = (shed0 - env.shed[:, :, :NP]).clamp(min=0).to(torch.float64)   # [G, 2, NP]
        drev = (env.stat_sell_rev - rev0).to(torch.float64)                   # [G, 2]
        # closed-form solo revenue per product as the attribution weight
        k = sold.long()
        hi = (g0.unsqueeze(1) + k).clamp(max=S1.shape[1] - 1)
        pidx = torch.arange(NP, device=device).view(1, 1, NP).expand(G, 2, NP)
        est = S1[pidx, hi] - S1[pidx, g0.unsqueeze(1).expand(G, 2, NP)]
        tot = est.sum(-1, keepdim=True)
        w = torch.where(tot > 0, est / tot.clamp(min=1e-9), torch.zeros_like(est))
        rattr = w * drev.unsqueeze(-1)                                        # [G, 2, NP], sums to drev
        # to sides
        s_units, s_rev = to_sides(sold), to_sides(rattr)
        both = (sold[:, 0] > 0) & (sold[:, 1] > 0)                            # [G, NP] same product, same step
        both2 = both.unsqueeze(1).expand(G, 2, NP)
        units.add_(s_units.sum(0)); rev.add_(s_rev.sum(0))
        units_ov.add_((s_units * both2).sum(0)); rev_ov.add_((s_rev * both2).sum(0))
        t = cur["t"]; h = t % 24; d = min(t // 24, 29)
        units_hr[:, h] += s_units.sum((0, 2)); rev_hr[:, h] += s_rev.sum((0, 2))
        units_day[:, d] += s_units.sum((0, 2)); rev_day[:, d] += s_rev.sum((0, 2))
        price_time.add_(price_tab[torch.arange(NP, device=device).view(1, NP).expand(G, NP), g0].sum(0))
        n_price += G
        return r

    env._process_market = wrapped

    obs, masks = env.reset()
    final = None
    with torch.no_grad():
        for t in range(T):
            cur["t"] = t
            oa = nets[na].act(obs, masks, deterministic=True)
            ob = nets[nb].act(obs, masks, deterministic=True)
            acts = {k: torch.where(row_is_a.view(-1, *([1] * (v.dim() - 1))), oa.actions[k], v)
                    for k, v in ob.actions.items()}
            obs, masks, _, _, infos = env.step(acts)
            if infos is not None and "money" in infos:
                final = infos
                break

    # ---- summary ----
    money = to_sides(final["money"].to(torch.float64).view(G, 2))
    srev = to_sides(final["sell_revenue"].to(torch.float64).view(G, 2))
    w = final["winner"].view(G)
    wins_a = float((w == a_seat).float().mean()) * 100
    hires = to_sides(final["hires"].to(torch.float64).view(G, 2))
    plants = to_sides(final["plants"].to(torch.float64).view(G, 2))
    harv = to_sides(final["harvested"].to(torch.float64).view(G, 2))
    anim = to_sides(final["animals"].to(torch.float64).view(G, 2))
    spend = srev + 3000 - money
    print("A = %s   B = %s   games %d   A wins %.1f%%" % (na, nb, G, wins_a))
    print("\n=== where the money comes from (means per game) ===")
    print("%-8s %10s %10s %10s %8s %8s %8s %8s %10s" % ("side", "money", "revenue", "spend", "hires", "plants", "harvest", "animals", "$/unit"))
    for s, n in ((0, "A"), (1, "B")):
        print("%-8s %10.0f %10.0f %10.0f %8.1f %8.1f %8.1f %8.1f %10.2f"
              % (n, money[:, s].mean(), srev[:, s].mean(), spend[:, s].mean(), hires[:, s].mean(), plants[:, s].mean(), harv[:, s].mean(), anim[:, s].mean(),
                 rev[s].sum() / units[s].sum().clamp(min=1)))
    print("gap: money %+.0f   revenue %+.0f   spend %+.0f   units %+.0f   (A minus B, per game)"
          % (money[:, 0].mean() - money[:, 1].mean(), srev[:, 0].mean() - srev[:, 1].mean(), spend[:, 0].mean() - spend[:, 1].mean(),
             (units[0].sum() - units[1].sum()) / G))

    print("\n=== per product (per game): units, revenue, realized $/unit, time-mean market price, timing = realized/mean ===")
    pm = price_time / max(1, n_price)
    print("%-11s | %7s %8s %7s %6s | %7s %8s %7s %6s | %7s" % ("product", "A units", "A rev", "A $/u", "A tim", "B units", "B rev", "B $/u", "B tim", "mkt $"))
    for p in range(NP):
        ua, ub = units[0, p] / G, units[1, p] / G
        ra, rb = rev[0, p] / G, rev[1, p] / G
        pa_, pb_ = ra / max(ua, 1e-9), rb / max(ub, 1e-9)
        print("%-11s | %7.1f %8.0f %7.2f %6.2f | %7.1f %8.0f %7.2f %6.2f | %7.2f"
              % (PRODUCTS[p], ua, ra, pa_, pa_ / max(float(pm[p]), 1e-9), ub, rb, pb_, pb_ / max(float(pm[p]), 1e-9), pm[p]))

    print("\n=== dump overlap: share of units sold in steps where the OTHER side sold the same product, and $/unit in those steps vs the rest ===")
    print("%-11s | %9s %9s %9s | %9s %9s %9s" % ("product", "A ov%", "A $/u ov", "A $/u solo", "B ov%", "B $/u ov", "B $/u solo"))
    for p in range(NP):
        row = [PRODUCTS[p]]
        for s in (0, 1):
            u, uo = float(units[s, p]), float(units_ov[s, p]); r_, ro = float(rev[s, p]), float(rev_ov[s, p])
            row += [100 * uo / max(u, 1e-9), ro / max(uo, 1e-9), (r_ - ro) / max(u - uo, 1e-9)]
        print("%-11s | %8.1f%% %9.2f %9.2f | %8.1f%% %9.2f %9.2f" % tuple(row))

    print("\n=== units sold by hour of day (per game) and $/unit ===")
    print("%4s | %8s %7s | %8s %7s" % ("hour", "A units", "A $/u", "B units", "B $/u"))
    for h in range(24):
        print("%4d | %8.1f %7.2f | %8.1f %7.2f" % (h, units_hr[0, h] / G, rev_hr[0, h] / units_hr[0, h].clamp(min=1), units_hr[1, h] / G, rev_hr[1, h] / units_hr[1, h].clamp(min=1)))
    print("\n=== units and revenue by 5-day block (per game) ===")
    print("%7s | %8s %8s | %8s %8s" % ("days", "A units", "A rev", "B units", "B rev"))
    for b in range(6):
        sl = slice(5 * b, 5 * b + 5)
        print("%2d-%-4d | %8.1f %8.0f | %8.1f %8.0f" % (5 * b + 1, 5 * b + 5, units_day[0, sl].sum() / G, rev_day[0, sl].sum() / G, units_day[1, sl].sum() / G, rev_day[1, sl].sum() / G))
    print("DECOMP DONE")


if __name__ == "__main__":
    main()

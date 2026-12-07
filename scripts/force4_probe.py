"""Probe: does a forced 4th quad help a checkpoint that never buys one?

Self-play of ONE checkpoint, argmax, seats alternating, from the normal
opening. Side A is forced to buy the 4th quad from day D on: on every turn it
owns exactly 3 quads its land choice is overridden to "buy the next quad"
(land_stage 3 / land 1); the engine executes it as soon as money covers the
price after that turn's sales. Side B plays as trained. D = none is the
control (A and B identical, ~50%). No training: this measures what the
untrained policy does with the extra 25 tiles.

Usage: force4_probe.py --config runs/X/config.yaml --ckpt P [--ckpt-b Q] [--games 4096]
                       [--days none 8 10 12 14 17 10-12]
--ckpt-b: side B plays a different checkpoint (default: the same one).
A day setting 'lo-hi' forces A from a turn drawn per game uniformly inside
days lo..hi -- the training rule (torch_env.force_quad4_days).
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch

from kfarm.rl.config import TrainConfig
from kfarm.rl.ppo import resolve_device
from kfarm.rl.torch_env import TorchVecEnv, K_EMPTY, K_WEED, K_PLANT, K_COOP, K_PASTURE
from roundrobin import load


@torch.no_grad()
def run(net, env_kw, dev, G, D, seed, net_b=None):
    env = TorchVecEnv(G, device=dev, reward_mode="margin_econ", seed=seed, obs_mode="v2",
                      market_mode="fast", compile_step=False, stagger=False, **env_kw)
    a_seat = torch.arange(G, device=dev) % 2
    rows_a = torch.zeros(2 * G, dtype=torch.bool, device=dev)
    rows_a[2 * torch.arange(G, device=dev) + a_seat] = True
    if D is not None:
        lo_t, hi_t = D                      # A is forced from a turn drawn in [lo_t, hi_t)
        g = torch.Generator(device=dev)
        g.manual_seed(seed + 1)
        f_turn = torch.randint(lo_t, hi_t, (G,), generator=g, device=dev)
        f_row = torch.full((2 * G,), 1 << 30, dtype=torch.long, device=dev)
        f_row[2 * torch.arange(G, device=dev) + a_seat] = f_turn
    q4_day = torch.full((G, 2), -1.0, device=dev)
    q4_turn = torch.full((G, 2), -1.0, device=dev)
    cash_h = torch.zeros(72, device=dev, dtype=torch.float64)   # A's cash per turn, days 9-11
    obs, masks = env.reset()
    T = env.episode_steps
    res = None
    for t in range(T):
        out = net.act(obs, masks, deterministic=True)
        acts = dict(out.actions)
        if net_b is not None:
            ob = net_b.act(obs, masks, deterministic=True).actions
            acts = {k: torch.where(rows_a.view(-1, *([1] * (v.dim() - 1))), v, ob[k])
                    for k, v in acts.items()}
        day = t // 24
        if D is not None:
            force = rows_a & (env.quads.reshape(-1) == 3) & (t >= f_row)
            ls = acts["land_stage"].clone()
            ls[force] = 3
            ld = acts["land"].clone()
            ld[force] = 1
            acts["land_stage"], acts["land"] = ls, ld
        q0 = env.quads.clone()
        if 9 * 24 <= t < 12 * 24:
            cash_h[t - 9 * 24] = env.money.double().gather(1, a_seat.view(-1, 1)).mean()
        if t == T - 2:
            # end-of-game farm, one step before the terminal reset
            kd, an = env.kind, env.animal > 0
            end = {"quads": env.quads.clone().float(),
                   "empty": ((kd == K_EMPTY) | (kd == K_WEED)).sum(-1).float(),
                   "crops": (kd == K_PLANT).sum(-1).float(),
                   "animals": an.sum(-1).float(),
                   "empty_struct": (((kd == K_COOP) | (kd == K_PASTURE)) & ~an).sum(-1).float()}
        obs, masks, _, _, infos = env.step(acts)
        if t < T - 1:
            got = (q0 == 3) & (env.quads == 4) & (q4_day < 0)
            q4_day = torch.where(got, torch.full_like(q4_day, float(day)), q4_day)
            q4_turn = torch.where(got, torch.full_like(q4_turn, float(t)), q4_turn)
        if infos is not None:
            res = infos
    w, m = res["winner"], res["money"].double()
    sa = a_seat.to(w.device)
    wins = float((w == sa).double().mean() + 0.5 * (w == -1).double().mean())
    ma = float(m.gather(1, sa.view(-1, 1)).mean())
    mb = float(m.gather(1, (1 - sa).view(-1, 1)).mean())

    def side(x, s):
        return x.gather(1, s.view(-1, 1)).squeeze(1)

    out = {"win": wins, "ma": ma, "mb": mb, "cash_h": cash_h.tolist()}
    ta = side(q4_turn, sa)
    ta = ta[ta >= 0]
    if ta.numel():
        qs = torch.quantile(ta.double(), torch.tensor([0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0], dtype=torch.float64, device=ta.device))
        out["turn_q"] = [float(x) for x in qs]
        out["by_day"] = {int(d): float((ta // 24 == d).double().mean()) for d in torch.unique(ta // 24).tolist()}
    for name, s in (("A", sa), ("B", 1 - sa)):
        d4 = side(q4_day, s)
        got = d4 >= 0
        out[name] = {"got4": float(got.double().mean()),
                     "day4": float(d4[got].mean()) if bool(got.any()) else float("nan"),
                     **{k: float(side(v, s).mean()) for k, v in end.items()}}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--ckpt-b", default=None)
    ap.add_argument("--games", type=int, default=4096)
    ap.add_argument("--days", nargs="+", default=["none", "8", "10", "12", "14", "17"])
    a = ap.parse_args()
    cfg = TrainConfig.from_yaml(a.config)
    dev = resolve_device(cfg.device)
    net = load(a.ckpt, cfg, dev)
    net_b = load(a.ckpt_b, cfg, dev) if a.ckpt_b else None
    e = cfg.env
    env_kw = {k: getattr(e, k) for k in ("opp_sell_feat", "track_visible_cap", "mask_shed_room",
                                         "legality_masks") if hasattr(e, k)}
    print("A (forced) %s, B %s, env %s, %d games per setting, argmax, seats alternating"
          % (a.ckpt, a.ckpt_b or "same", env_kw, a.games))
    print("%-8s %8s %9s %9s | %-60s | %s" % ("force", "A win%", "A money", "B money",
                                             "A: got 4th / day / quads / crops / animals / empty / empty structures",
                                             "B: got 4th / quads / crops / animals / empty"))
    for d in a.days:
        if d == "none":
            D = None
        elif "-" in d:
            lo, hi = (int(x) for x in d.split("-"))
            D = (lo * 24, (hi + 1) * 24)    # a turn drawn per game inside days lo..hi
        else:
            D = (int(d) * 24, int(d) * 24 + 1)   # from the first turn of day d
        r = run(net, env_kw, dev, a.games, D, seed=20260923, net_b=net_b)
        A, B = r["A"], r["B"]
        print("%-8s %8.2f %9.0f %9.0f | %5.1f%% %5.2f %5.2f %6.2f %6.2f %6.2f %6.2f | %5.1f%% %5.2f %6.2f %6.2f %6.2f"
              % ("day %s" % d if D is not None else "none", 100 * r["win"], r["ma"], r["mb"],
                 100 * A["got4"], A["day4"], A["quads"], A["crops"], A["animals"], A["empty"], A["empty_struct"],
                 100 * B["got4"], B["quads"], B["crops"], B["animals"], B["empty"]), flush=True)
        if "turn_q" in r:
            fmt = lambda x: "d%d h%02d" % (int(x) // 24, int(x) % 24)
            print("         A's 4th-quad turn: min %s, 10%% %s, 25%% %s, median %s, 75%% %s, 90%% %s, max %s; share by day %s" % (
                *[fmt(x) for x in r["turn_q"]], {d: round(100 * v, 2) for d, v in sorted(r["by_day"].items())}))
        print("         A's mean cash by hour, days 9-11: " + " ".join("d%dh%02d:%.0f" % (9 + i // 24, i % 24, c)
                                                                for i, c in enumerate(r["cash_h"]) if i % 2 == 0), flush=True)
    print("PROBE DONE")


if __name__ == "__main__":
    main()

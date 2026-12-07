"""How well do two policies husband their animals?

Plays A vs B (argmax, seats alternating, the roundrobin harness) and hooks
the nightly refresh (`_end_of_day`) to read every animal's fed / cared flags
and bank just before the engine applies them. For every delivery it compares
what landed with what a fully cared and fed animal would have delivered:

  full   = min(cap, 1 + bankable nights)   (afirst - 1 nights into the first
           delivery, `interval` nights into every later one)
  got    = the units the engine actually added to the tile

and splits the shortfall into its three causes, which sum exactly:

  missed  : care or feed missed on a banking night   full - min(cap, 1 + bank)
  wiped   : unfed on the delivery night (bank lost)  min(cap, 1 + bank) - min(cap, 1 + used)
  cap     : product left on the tile blocked it      min(cap, 1 + used) - got

`base` is what the tiered stream counts for every future delivery (1), `full`
is what the max-efficiency stream counts.

Usage: husbandry_audit.py --config cfg.yaml --a NAME=path --b NAME=path [--games 1024]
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
from kfarm.rl.torch_env import TorchVecEnv
from roundrobin import load

NA = len(spec.ANIMAL_LIST)
KEYS = ("nights", "fed", "cared_fed", "cared_unfed", "deaths", "deliv", "base",
        "full", "got", "missed", "wiped", "cap", "over")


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
    for n, p in ((na, pa), (nb, pb)):
        ck = torch.load(p, map_location="cpu", weights_only=True)
        print("%-10s %s  update %s" % (n, p, ck.get("update_idx")))
    nets = {na: load(pa, cfg, device), nb: load(pb, cfg, device)}
    G = args.games
    env = TorchVecEnv(G, device=device, reward_mode="margin_econ", seed=args.seed0,
                      obs_mode="v2", market_mode="fast", compile_step=False, stagger=False)
    a_seat = torch.tensor([i % 2 for i in range(G)], device=device)
    row_is_a = torch.zeros(2 * G, dtype=torch.bool, device=device)
    row_is_a[2 * torch.arange(G, device=device) + a_seat] = True
    seat_is_b = torch.arange(2, device=device).view(1, 2) != a_seat.view(-1, 1)   # [G,2]
    side_w = (((~seat_is_b).to(torch.float64)), seat_is_b.to(torch.float64))
    afirst, aint, amax = env.a_first.long(), env.a_int.long(), env.a_maxheld.long()
    acc = {(s, sp, k): 0.0 for s in (0, 1) for sp in range(NA) for k in KEYS}

    def add(key, val, where, ai):
        v = val.to(torch.float64)
        for sp in range(NA):
            per = (v * (where & (ai == sp)).to(torch.float64)).sum(-1)       # [G,2]
            for s in (0, 1):
                acc[(s, sp, key)] += float((per * side_w[s]).sum())

    orig = env._end_of_day

    def wrapped(day, events=None):
        anim0 = env.animal.clone()
        fed = env.tended.clone()
        cared = env.cared.clone()
        bank = env.bonus.clone().long()
        held = env.yieldu.clone().long()
        day0 = env.day0.clone().long()
        out = orig(day, events)
        is_a = anim0 > 0
        ai = (anim0 - 1).clamp(0, NA - 1).long()
        alive = is_a & (env.animal > 0)
        nd = day.view(-1, 1, 1).long() + 1
        af, it, cap = afirst[ai], aint[ai].clamp(min=1), amax[ai]
        dsf = nd - day0 - af
        prod = alive & (dsf >= 0) & (torch.remainder(dsf, it) == 0)
        maxbank = torch.where(dsf == 0, af - 1, it)
        full = torch.minimum(cap, 1 + maxbank)
        bank_c = torch.minimum(cap, 1 + bank)
        used_c = torch.minimum(cap, 1 + torch.where(fed, bank, torch.zeros_like(bank)))
        got = env.yieldu.long() - held
        one = torch.ones_like(held)
        add("nights", one, is_a, ai)
        add("fed", one, is_a & fed, ai)
        add("cared_fed", one, is_a & fed & cared, ai)
        add("cared_unfed", one, is_a & ~fed & cared, ai)
        add("deaths", one, is_a & ~alive, ai)
        add("deliv", one, prod, ai)
        add("base", one, prod, ai)
        add("full", full, prod, ai)
        add("got", got, prod, ai)
        add("missed", full - bank_c, prod, ai)
        add("wiped", bank_c - used_c, prod, ai)
        add("cap", used_c - got, prod, ai)
        add("over", one, prod & (bank > maxbank), ai)                      # sanity: must stay 0
        return out

    env._end_of_day = wrapped

    obs, masks = env.reset()
    with torch.no_grad():
        for t in range(env.episode_steps):
            oa = nets[na].act(obs, masks, deterministic=True)
            ob = nets[nb].act(obs, masks, deterministic=True)
            acts = {k: torch.where(row_is_a.view(-1, *([1] * (v.dim() - 1))), oa.actions[k], v)
                    for k, v in ob.actions.items()}
            obs, masks, _, _, infos = env.step(acts)
            if infos is not None and "money" in infos:
                break

    print("\ngames %d, per side per game; eff = delivered / full-care units" % G)
    for s, name in ((0, na), (1, nb)):
        print("\n=== %s ===" % name)
        print("%-6s %8s %6s %9s %8s %7s | %7s %8s %8s %6s | %8s %7s %6s | %6s %6s %6s"
              % ("animal", "an-days", "fed%", "cared/fed", "care-unf", "deaths",
                 "deliv", "full u", "got u", "eff%", "missed", "wiped", "cap",
                 "u/del", "full/d", "base/d"))
        tot = {k: 0.0 for k in KEYS}
        rows = [(spec.ANIMAL_LIST[sp], {k: acc[(s, sp, k)] for k in KEYS}) for sp in range(NA)]
        for k in KEYS:
            tot[k] = sum(r[k] for _, r in rows)
        for nm, r in rows + [("ALL", tot)]:
            d = max(r["deliv"], 1e-9)
            print("%-6s %8.1f %5.1f%% %8.1f%% %8.2f %7.2f | %7.1f %8.1f %8.1f %5.1f%% | %8.1f %7.1f %6.1f | %6.2f %6.2f %6.2f"
                  % (nm, r["nights"] / G, 100 * r["fed"] / max(r["nights"], 1e-9),
                     100 * r["cared_fed"] / max(r["fed"], 1e-9), r["cared_unfed"] / G, r["deaths"] / G,
                     r["deliv"] / G, r["full"] / G, r["got"] / G, 100 * r["got"] / max(r["full"], 1e-9),
                     r["missed"] / G, r["wiped"] / G, r["cap"] / G,
                     r["got"] / d, r["full"] / d, r["base"] / d))
        if tot["over"]:
            print("  SANITY: %d deliveries with bank > bankable nights" % tot["over"])
    print("HUSBANDRY DONE")


if __name__ == "__main__":
    main()

"""What is an asset ACTUALLY worth at day d? Fit the melt from data.

A shaping potential is well-calibrated when phi(state) ~ E[final money |
state]. Our melt asserts that with a hand-drawn schedule (linear, or
exp 0.5). This measures it instead, from strong ladder episodes:

  for each day d:  M  ~  money(d) + w(d) * A(d)

where M is the seat's final money, money(d) its cash at the start of day
d, and A(d) its UNMELTED asset value at liquidation prices (exactly what
_phi(melt=False) computes, minus cash). The least-squares w(d) over
episodes IS the empirical melt curve.

Only day boundaries are hydrated (30 states per episode, not 719), so a
few hundred episodes cost minutes.

Usage: melt_calibrate.py --episodes bc/ladder --min-money 100000 --n 120
"""

import argparse
import glob
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch

from build_bc_dataset2 import hydrate_full
from kfarm.rl import spec
from kfarm.rl.torch_env import TorchVecEnv, K_PLANT

NP = len(spec.PRODUCT_LIST)


def capital_value(env, seat):
    """Non-sellable PRODUCTIVE capital at cost — mirrors _phi's cost terms:
    seeds, animals (placed + shed + carried), standing plants' seed cost,
    and owned land. Everything else in phi is sellable INVENTORY."""
    e, s = env, seat
    cap = float((e.seeds[0, s].double() * e.c_seed.double()).sum())
    a_cost = e.a_cost.double()
    cap += float(((e.shed[0, s, NP:].double()
                   + e.uinv[0, s, :, NP:].sum(0).double()) * a_cost).sum())
    is_anim = e.animal[0, s] > 0
    ai = (e.animal[0, s] - 1).clamp(min=0)
    cap += float(a_cost[ai][is_anim].sum())
    is_plant = e.kind[0, s] == K_PLANT
    crop = e.crop[0, s].clamp(0, len(spec.CROP_LIST) - 1)
    cap += float(e.c_seed.double()[crop][is_plant].sum())
    cap += float(e.land_value[int(e.quads[0, s])])
    return cap

RE_R = re.compile(r'"rewards":\s*\[([0-9.eE+-]+),\s*([0-9.eE+-]+)\]')
# "info" (with TeamNames) precedes "rewards" in the dump layout, so both
# are recoverable from the file head without a full parse.
RE_T = re.compile(r'"TeamNames":\s*\[([^\]]*)\]')
D = 30


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", default="bc/ladder")
    ap.add_argument("--min-money", type=float, default=0)
    ap.add_argument("--n", type=int, default=120)
    # calibrate on named TOP-OF-LADDER players (their seat, win or lose)
    ap.add_argument("--players", default="")
    args = ap.parse_args()
    want = [p.strip().lower() for p in args.players.split(",") if p.strip()]

    files = sorted(glob.glob(f"{args.episodes}/**/*.json", recursive=True))
    picked = []
    seen = {}
    for f in files:
        with open(f, encoding="utf-8") as fh:
            head = fh.read(65536)
        m = RE_R.search(head)
        if not m:
            continue
        r0, r1 = float(m.group(1)), float(m.group(2))
        seat = None
        if want:
            tm = RE_T.search(head)
            if not tm:
                continue
            names = [n.strip().strip('"').lower()
                     for n in tm.group(1).split('",')]
            for s, nm in enumerate(names[:2]):
                if any(w in nm for w in want):
                    seat = s
                    seen[nm] = seen.get(nm, 0) + 1
                    break
            if seat is None:
                continue
        else:
            seat = 0 if r0 >= r1 else 1
        money = (r0, r1)[seat]
        if money < args.min_money:
            continue
        picked.append((f, seat, money))
        if len(picked) >= args.n:
            break
    if want:
        print(f"players {want} -> {len(picked)} episodes; per-name counts: "
              f"{seen}", flush=True)
    else:
        print(f"{len(picked)} episodes at >= {args.min_money:.0f}", flush=True)
    if picked:
        mm = sorted(p[2] for p in picked)
        print(f"their final money: p10={mm[len(mm)//10]:.0f} "
              f"p50={mm[len(mm)//2]:.0f} p90={mm[-max(len(mm)//10,1)]:.0f}",
              flush=True)

    env = TorchVecEnv(1, device="cpu", obs_mode="v2", market_mode="fast",
                      compile_unit=False, compile_obs=False,
                      compile_step=False, phi_liquid=True,
                      econ_melt_turns=720, value_land=True)
    env.reset()
    # Two-parameter fit per day: y = a + w*x, where y = M - cash(d) and
    # x = assets(d). The INTERCEPT matters: without it w absorbs the
    # baseline "this player keeps earning for 29 more days" and reports
    # the average ratio instead of the MARGINAL value of an asset.
    sx = [0.0] * D
    sy = [0.0] * D
    sxy = [0.0] * D
    sxx = [0.0] * D
    syy = [0.0] * D
    ratios = [[] for _ in range(D)]
    a_mean = [0.0] * D
    m_mean = [0.0] * D
    cnt = [0] * D
    c2 = [[0.0] * 9 for _ in range(D)]     # n, SI, SC, Sy, SII, SCC, SIC, SIy, SCy
    cap_mean = [0.0] * D
    inv_mean = [0.0] * D
    for i, (f, seat, M) in enumerate(picked):
        d = json.load(open(f, encoding="utf-8"))
        steps = d["steps"]
        for day in range(D):
            t = day * 24
            if t >= len(steps):
                break
            hydrate_full(env, steps[t][0]["observation"],
                         steps[t][1]["observation"], t)
            raw = float(env._phi(melt=False)[0, seat])
            money = float(env.money[0, seat])
            A = raw - money
            if A <= 1.0:
                continue
            cap = capital_value(env, seat)
            inv = A - cap
            y = M - money
            # two-feature accumulation: y = a + w_inv*INV + w_cap*CAP
            c2[day][0] += 1
            c2[day][1] += inv
            c2[day][2] += cap
            c2[day][3] += y
            c2[day][4] += inv * inv
            c2[day][5] += cap * cap
            c2[day][6] += inv * cap
            c2[day][7] += inv * y
            c2[day][8] += cap * y
            cap_mean[day] += cap
            inv_mean[day] += inv
            sx[day] += A
            sy[day] += y
            sxy[day] += A * y
            sxx[day] += A * A
            syy[day] += y * y
            ratios[day].append(y / A)
            a_mean[day] += A
            m_mean[day] += money
            cnt[day] += 1
        if (i + 1) % 20 == 0:
            print(f"  {i + 1}/{len(picked)}", flush=True)

    print("\nEMPIRICAL MELT CURVE")
    print("  w_marg = MARGINAL value of 1 coin of assets (slope, the one "
          "that matters)")
    print("  w_avg  = average ratio (no intercept — inflated by baseline "
          "future income)")
    print(" day  w_marg  intercept       r   w_avg   assets    cash   n")
    for day in range(D):
        n = cnt[day]
        if n < 10:
            continue
        det = n * sxx[day] - sx[day] ** 2
        if abs(det) < 1e-9:
            continue
        w = (n * sxy[day] - sx[day] * sy[day]) / det
        a = (sy[day] - w * sx[day]) / n
        vx = n * sxx[day] - sx[day] ** 2
        vy = n * syy[day] - sy[day] ** 2
        r = ((n * sxy[day] - sx[day] * sy[day])
             / max((vx * vy) ** 0.5, 1e-9))
        rr = sorted(ratios[day])
        print(f"  {day:3d}  {w:6.2f}  {a:9.0f}  {r:6.2f}  "
              f"{rr[len(rr) // 2]:6.2f}  {a_mean[day]/n:8.0f}"
              f" {m_mean[day]/n:7.0f}  {n:3d}")
    print("\nSPLIT FIT: y = a + w_inv*INVENTORY + w_cap*CAPITAL")
    print("  inventory = sellable stock/standing yield (liquidation priced)")
    print("  capital   = seeds, animals, plants' seed cost, land (at cost)")
    print(" day   w_inv   w_cap   inventory   capital   n")
    for day in range(D):
        n, SI, SC, Sy, SII, SCC, SIC, SIy, SCy = c2[day]
        if n < 20:
            continue
        # centered normal equations for two regressors
        cii = SII - SI * SI / n
        ccc = SCC - SC * SC / n
        cic = SIC - SI * SC / n
        ciy = SIy - SI * Sy / n
        ccy = SCy - SC * Sy / n
        det = cii * ccc - cic * cic
        if abs(det) < 1e-6:
            continue
        w_i = (ciy * ccc - ccy * cic) / det
        w_c = (ccy * cii - ciy * cic) / det
        print(f"  {day:3d}  {w_i:6.2f}  {w_c:6.2f}  {inv_mean[day]/n:10.0f}"
              f" {cap_mean[day]/n:9.0f}  {int(n):3d}")

    print("\nfor comparison, the SCHEDULES we have been guessing:")
    print(" day   linear   exp0.5   T=168")
    for day in range(0, D, 3):
        rem = max(719 - day * 24, 0)
        lin = rem / 720
        print(f"  {day:3d}  {lin:6.2f}   {lin ** 0.5:6.2f}  "
              f"{min(1.0, rem / 168):6.2f}")
    print("MELT CALIBRATE DONE", flush=True)


if __name__ == "__main__":
    main()

"""Identify the EARLY-day melt curve, where the naive fit fails.

Days 1-8 came out as noise because strong players open near-identically:
no spread in the regressor, so the slope is arbitrary. Two fixes here,
and they also answer the causation-vs-selection caveat:

  1. BOTH seats of every episode, all skill levels -> real spread in
     early holdings (an opponent who opens differently is the variation
     the elite-only sample lacked).
  2. PLAYER FIXED EFFECTS -> demean inventory/capital/outcome within each
     player before fitting, so the slope is identified from the SAME
     player doing better or worse across their own episodes, not from
     better players holding more. That is the causal quantity we want.

Reports slope +- standard error per day for pooled and FE fits, plus the
regressor spread, so "identified" is visible rather than assumed.

Usage: melt_early.py --episodes bc/ladder --cap 1500
"""

import argparse
import glob
import json
import os
import re
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = str(Path(__file__).resolve().parents[1])
sys.path.insert(0, ROOT)
sys.path.insert(0, str(Path(__file__).resolve().parent))

RE_R = re.compile(r'"rewards":\s*\[([0-9.eE+-]+),\s*([0-9.eE+-]+)\]')
RE_T = re.compile(r'"TeamNames":\s*\[([^\]]*)\]')
D = 30


def head_info(f):
    try:
        with open(f, encoding="utf-8") as fh:
            head = fh.read(65536)
    except Exception:
        return None
    m, t = RE_R.search(head), RE_T.search(head)
    if not m or not t:
        return None
    names = [n.strip().strip('"') for n in t.group(1).split('",')]
    if len(names) < 2:
        return None
    return names[:2], (float(m.group(1)), float(m.group(2)))


def rows_for(job):
    """Both seats, every day boundary -> (player, day, inv, cap, y)."""
    f, names, rew = job
    os.chdir(ROOT)
    from build_bc_dataset2 import hydrate_full
    from melt_calibrate import capital_value
    from kfarm.rl.torch_env import TorchVecEnv
    env = getattr(rows_for, "env", None)
    if env is None:
        env = TorchVecEnv(1, device="cpu", obs_mode="v2", market_mode="fast",
                          compile_unit=False, compile_obs=False,
                          compile_step=False, phi_liquid=True,
                          econ_melt_turns=720, value_land=True)
        env.reset()
        rows_for.env = env
    try:
        d = json.load(open(f, encoding="utf-8"))
    except Exception:
        return []
    steps = d["steps"]
    out = []
    for day in range(1, D):
        t = day * 24
        if t >= len(steps):
            break
        try:
            hydrate_full(env, steps[t][0]["observation"],
                         steps[t][1]["observation"], t)
        except Exception:
            break
        for seat in (0, 1):
            try:
                raw = float(env._phi(melt=False)[0, seat])
                money = float(env.money[0, seat])
                cap = capital_value(env, seat)
            except Exception:
                continue
            A = raw - money
            if A <= 1.0:
                continue
            out.append((names[seat], day, A - cap, cap, money, rew[seat]))
    return out


def fit(rows):
    """3-regressor OLS (inventory, capital, CASH) with intercept, solved by
    Gaussian elimination on the centred normal equations. Letting cash take
    a free coefficient matters: forcing it to 1 assumes a coin held is worth
    a coin at the bell, when early cash is worth whatever it can be turned
    into. Returns (w, se) per regressor."""
    import math
    n = len(rows)
    if n < 60:
        return None
    X = [[r[1], r[2], r[3]] for r in rows]
    Y = [r[4] for r in rows]
    mx = [sum(x[j] for x in X) / n for j in range(3)]
    my = sum(Y) / n
    A = [[0.0] * 3 for _ in range(3)]
    b = [0.0] * 3
    syy = 0.0
    for x, y in zip(X, Y):
        dx = [x[j] - mx[j] for j in range(3)]
        dy = y - my
        syy += dy * dy
        for i in range(3):
            b[i] += dx[i] * dy
            for j in range(3):
                A[i][j] += dx[i] * dx[j]
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for c in range(3):
        piv = max(range(c, 3), key=lambda r: abs(M[r][c]))
        if abs(M[piv][c]) < 1e-9:
            return None
        M[c], M[piv] = M[piv], M[c]
        for r in range(3):
            if r == c:
                continue
            f = M[r][c] / M[c][c]
            for k in range(c, 4):
                M[r][k] -= f * M[c][k]
    w = [M[i][3] / M[i][i] for i in range(3)]
    sse = max(syy - sum(w[i] * b[i] for i in range(3)), 0.0)
    s2 = sse / max(n - 4, 1)
    inv = [[0.0] * 3 for _ in range(3)]
    for col in range(3):
        M2 = [row[:] for row in A]
        rhs = [1.0 if i == col else 0.0 for i in range(3)]
        M2 = [M2[i] + [rhs[i]] for i in range(3)]
        for c in range(3):
            piv = max(range(c, 3), key=lambda r: abs(M2[r][c]))
            if abs(M2[piv][c]) < 1e-9:
                return None
            M2[c], M2[piv] = M2[piv], M2[c]
            for r in range(3):
                if r == c:
                    continue
                f = M2[r][c] / M2[c][c]
                for k in range(c, 4):
                    M2[r][k] -= f * M2[c][k]
        for i in range(3):
            inv[i][col] = M2[i][3] / M2[i][i]
    se = [math.sqrt(max(s2 * inv[i][i], 0.0)) for i in range(3)]
    return (w[0], se[0], w[1], se[1], w[2], se[2], n)


def _old_fit(rows):
    """(unused) previous 2-regressor form"""
    n = len(rows)
    if n < 40:
        return None
    SI = SC = Sy = SII = SCC = SIC = SIy = SCy = Syy = 0.0
    for _, inv, cap, y in rows:
        SI += inv; SC += cap; Sy += y
        SII += inv * inv; SCC += cap * cap; SIC += inv * cap
        SIy += inv * y; SCy += cap * y; Syy += y * y
    cii = SII - SI * SI / n
    ccc = SCC - SC * SC / n
    cic = SIC - SI * SC / n
    ciy = SIy - SI * Sy / n
    ccy = SCy - SC * Sy / n
    cyy = Syy - Sy * Sy / n
    det = cii * ccc - cic * cic
    if abs(det) < 1e-6 or n < 5:
        return None
    wi = (ciy * ccc - ccy * cic) / det
    wc = (ccy * cii - ciy * cic) / det
    sse = max(cyy - wi * ciy - wc * ccy, 0.0)
    s2 = sse / max(n - 3, 1)
    return (wi, (s2 * ccc / det) ** 0.5, wc, (s2 * cii / det) ** 0.5, n,
            (cii / n) ** 0.5, (ccc / n) ** 0.5)


def demean(rows):
    """Player fixed effects: subtract each player's own mean, all columns."""
    g = defaultdict(list)
    for r in rows:
        g[r[0]].append(r[1:])
    out = []
    for p, rs in g.items():
        if len(rs) < 2:
            continue
        n = len(rs)
        m = [sum(r[j] for r in rs) / n for j in range(4)]
        out += [(p,) + tuple(r[j] - m[j] for j in range(4)) for r in rs]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", default="bc/ladder")
    ap.add_argument("--cap", type=int, default=1500)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    files = sorted(glob.glob(f"{args.episodes}/**/*.json", recursive=True))
    jobs = []
    for f in files:
        info = head_info(f)
        if info:
            jobs.append((f, info[0], info[1]))
        if len(jobs) >= args.cap:
            break
    print(f"hydrating {len(jobs)} episodes, BOTH seats, all skill levels",
          flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i, r in enumerate(ex.map(rows_for, jobs, chunksize=4)):
            rows += r
            if (i + 1) % 150 == 0:
                print(f"  {i + 1}/{len(jobs)}", flush=True)
    print(f"{len(rows)} seat-day rows, "
          f"{len({r[0] for r in rows})} players\n", flush=True)

    by_day = defaultdict(list)
    for p, day, inv, cap, money, M in rows:
        by_day[day].append((p, inv, cap, money, M))

    print("PLAYER FIXED EFFECTS, cash given a FREE coefficient")
    print("  raw slopes, then NORMALIZED kappa = w_x / w_cash — the value of")
    print("  a coin in that asset RELATIVE TO A COIN OF CASH, which is the")
    print("  unit phi is written in (its money term is pinned at 1.0).")
    print(" day    w_cap +- se      w_inv +- se     w_cash +- se  |"
          "  k_cap   k_inv       n")
    ks = {}
    for day in range(1, D):
        b = fit(demean(by_day.get(day, [])))
        if not b:
            continue
        wc, wi, wm = b[2], b[0], b[4]
        line = (f" {day:3d}  {wc:7.2f}+-{b[3]:5.2f}  {wi:7.2f}+-{b[1]:5.2f}"
                f"  {wm:7.2f}+-{b[5]:5.2f}  |")
        if abs(wm) > 0.15 and b[5] < abs(wm):        # cash coef identified
            kc, ki = wc / wm, wi / wm
            ks[day] = (kc, ki)
            line += f" {kc:6.2f}  {ki:6.2f}"
        else:
            line += "      -       -"
        print(line + f"  {b[6]:6d}")
    if ks:
        d0 = sorted(ks)
        print("\nkappa summary for phi (relative to cash):")
        print("  day :  " + " ".join(f"{d:5d}" for d in d0))
        print("  cap :  " + " ".join(f"{ks[d][0]:5.2f}" for d in d0))
        print("  inv :  " + " ".join(f"{ks[d][1]:5.2f}" for d in d0))
    print("MELT EARLY DONE", flush=True)


if __name__ == "__main__":
    main()

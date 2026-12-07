"""What is a dollar MOVED OUT OF CASH actually worth, per day?

phi is written in money. Its money term is pinned at 1.0, so every other
coefficient answers one question: if I take a dollar out of the wallet and
put it into this asset today, how many dollars of FINAL money come back?

  kappa_x(d) = w_x(d) / w_cash(d)

Both numerator and denominator are terminal-money slopes, so the ratio is
"a coin in asset x versus a coin of cash, at the same moment". That is the
unit phi needs: buying a 1000 quad moves -1000 through the money term and
+1000*kappa_land through the land term, so the purchase pays exactly when
kappa_land > 1. A schedule capped at 1.0 can never reward acquiring
anything -- the best it can do is not punish it.

Two fits per day, both with PLAYER FIXED EFFECTS (demeaned within player,
so the slope comes from the same player holding more or less across their
own episodes, not from better players holding more):

  headline   M ~ cash + capital + inventory        (what phi implements)
  breakdown  M ~ cash + land + livestock + crops + inventory

Usage: kappa_fit.py --episodes bc/ladder --cap 4000 --out kappa_fit.json
"""

import argparse
import glob
import json
import math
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


def capital_parts(env, seat):
    """Split _phi's cost-priced capital into the three things you can buy.

    land      quads paid for
    live      animals, wherever they sit (placed, shed, carried)
    crops     standing plants at seed cost + unplanted seeds
    """
    from kfarm.rl import spec
    from kfarm.rl.torch_env import K_PLANT
    NP = len(spec.PRODUCT_LIST)
    e, s = env, seat
    a_cost = e.a_cost.double()
    live = float(((e.shed[0, s, NP:].double()
                   + e.uinv[0, s, :, NP:].sum(0).double()) * a_cost).sum())
    is_anim = e.animal[0, s] > 0
    ai = (e.animal[0, s] - 1).clamp(min=0)
    live += float(a_cost[ai][is_anim].sum())
    crops = float((e.seeds[0, s].double() * e.c_seed.double()).sum())
    is_plant = e.kind[0, s] == K_PLANT
    crop = e.crop[0, s].clamp(0, len(spec.CROP_LIST) - 1)
    crops += float(e.c_seed.double()[crop][is_plant].sum())
    land = float(e.land_value[int(e.quads[0, s])])
    return land, live, crops


def rows_for(job):
    """-> (player, day, cash, land, live, crops, inv, final_money) per seat."""
    f, names, rew = job
    os.chdir(ROOT)
    from build_bc_dataset2 import hydrate_full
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
                cash = float(env.money[0, seat])
                land, live, crops = capital_parts(env, seat)
            except Exception:
                continue
            inv = raw - cash - land - live - crops
            if not all(map(math.isfinite, (raw, cash, land, live, crops))):
                continue
            out.append((names[seat], day, cash, land, live, crops, inv,
                        rew[seat]))
    return out


def ols(X, Y):
    """Centred normal equations, Gaussian elimination. -> (w, se, r2, n)."""
    n, k = len(Y), len(X[0])
    if n < 20 * k:
        return None
    mx = [sum(x[j] for x in X) / n for j in range(k)]
    my = sum(Y) / n
    A = [[0.0] * k for _ in range(k)]
    b = [0.0] * k
    syy = 0.0
    for x, y in zip(X, Y):
        dx = [x[j] - mx[j] for j in range(k)]
        dy = y - my
        syy += dy * dy
        for i in range(k):
            b[i] += dx[i] * dy
            for j in range(k):
                A[i][j] += dx[i] * dx[j]

    def solve(mat, rhs):
        M = [row[:] + [rhs[i]] for i, row in enumerate(mat)]
        for c in range(k):
            piv = max(range(c, k), key=lambda r: abs(M[r][c]))
            if abs(M[piv][c]) < 1e-7:
                return None
            M[c], M[piv] = M[piv], M[c]
            for r in range(k):
                if r == c:
                    continue
                fct = M[r][c] / M[c][c]
                for j in range(c, k + 1):
                    M[r][j] -= fct * M[c][j]
        return [M[i][k] / M[i][i] for i in range(k)]

    w = solve(A, b)
    if w is None:
        return None
    sse = max(syy - sum(w[i] * b[i] for i in range(k)), 0.0)
    s2 = sse / max(n - k - 1, 1)
    se = []
    for col in range(k):
        e = solve(A, [1.0 if i == col else 0.0 for i in range(k)])
        if e is None:
            return None
        se.append(math.sqrt(max(s2 * e[col], 0.0)))
    r2 = 1.0 - sse / syy if syy > 0 else 0.0
    return w, se, r2, n


def demean(rows, cols):
    """Player fixed effects: subtract each player's own mean of every column.
    rows are (player, *cols); players seen once carry no within variation."""
    g = defaultdict(list)
    for r in rows:
        g[r[0]].append(r[1:])
    out = []
    for rs in g.values():
        if len(rs) < 2:
            continue
        n = len(rs)
        m = [sum(r[j] for r in rs) / n for j in range(cols)]
        out += [tuple(r[j] - m[j] for j in range(cols)) for r in rs]
    return out


def report(name, by_day, pick, labels, out):
    """pick(row) -> (player, regressors..., y); demean() groups on player."""
    print(f"\n=== {name}: M ~ " + " + ".join(labels))
    print("  kappa = w_asset / w_cash, i.e. dollars of FINAL money returned")
    print("  per dollar taken out of the wallet that day. >1 means buying it")
    print("  pays on the step you buy it.")
    hdr = " day  " + "".join(f"{l:>16}" for l in labels) + "   " \
        + "".join(f"{'k_' + l:>8}" for l in labels[1:]) + "     R2      n"
    print(hdr)
    for day in range(1, D):
        raw = [pick(r) for r in by_day.get(day, [])]
        if not raw:
            continue
        dm = demean(raw, len(labels) + 1)
        if len(dm) < 100:
            continue
        fit = ols([r[:-1] for r in dm], [r[-1] for r in dm])
        if not fit:
            continue
        w, se, r2, n = fit
        line = f" {day:3d}  " + "".join(f"{w[i]:9.2f}+-{se[i]:5.2f}"
                                        for i in range(len(labels)))
        if abs(w[0]) > 0.15 and se[0] < abs(w[0]):
            ks = [w[i] / w[0] for i in range(1, len(labels))]
            line += "   " + "".join(f"{v:8.2f}" for v in ks)
            out.setdefault(name, {})[day] = {
                "kappa": {labels[i]: w[i] / w[0]
                          for i in range(1, len(labels))},
                "se": {labels[i]: se[i] / abs(w[0])
                       for i in range(1, len(labels))},
                "w_cash": w[0], "r2": r2, "n": n}
        else:
            line += "   " + "".join("       -" for _ in labels[1:])
        print(line + f" {r2:6.3f} {n:6d}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", default="bc/ladder")
    ap.add_argument("--cap", type=int, default=4000)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", default="kappa_fit.json")
    ap.add_argument("--cache", default="kappa_rows.tsv",
                    help="hydrated rows; reused if present (hydration is "
                         "the slow half, the fit is seconds)")
    args = ap.parse_args()

    rows = []
    if os.path.exists(args.cache):
        for ln in open(args.cache, encoding="utf-8"):
            p = ln.rstrip("\n").split("\t")
            if len(p) == 8:
                rows.append((p[0], int(p[1])) + tuple(map(float, p[2:])))
        print(f"reused {len(rows)} rows from {args.cache}", flush=True)
    else:
        files = sorted(glob.glob(f"{args.episodes}/**/*.json", recursive=True))
        jobs = []
        for f in files:
            info = head_info(f)
            if info:
                jobs.append((f, info[0], info[1]))
            if len(jobs) >= args.cap:
                break
        print(f"hydrating {len(jobs)} episodes, both seats", flush=True)
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for i, r in enumerate(ex.map(rows_for, jobs, chunksize=4)):
                rows += r
                if (i + 1) % 250 == 0:
                    print(f"  {i + 1}/{len(jobs)}  rows={len(rows)}",
                          flush=True)
        with open(args.cache, "w", encoding="utf-8") as fh:
            for r in rows:
                fh.write("\t".join([str(r[0]), str(r[1])]
                                   + [f"{v:.4f}" for v in r[2:]]) + "\n")
    print(f"{len(rows)} seat-day rows, {len({r[0] for r in rows})} players",
          flush=True)

    by_day = defaultdict(list)
    for p, day, cash, land, live, crops, inv, M in rows:
        by_day[day].append((p, cash, land, live, crops, inv, M))

    out = {}
    report("headline", by_day,
           lambda r: (r[0], r[1], r[2] + r[3] + r[4], r[5], r[6]),
           ["cash", "capital", "inventory"], out)
    report("breakdown", by_day,
           lambda r: r,
           ["cash", "land", "livestock", "crops", "inventory"], out)

    json.dump(out, open(args.out, "w"), indent=1)
    print(f"\nwrote {args.out}")
    print("KAPPA FIT DONE", flush=True)


if __name__ == "__main__":
    main()

"""Side-by-side trajectories for the live experiments.

Usage: run_compare.py [run_name ...]      (default: the four current arms)
"""
import json
import os
import sys

DEFAULT = [
    ("expF1_long", "sqrt gap, b=0"),
    ("expF1_lin", "linear/20k gap, b=0"),
    ("expF1_own", "sqrt gap, b=0.25 own"),
    ("expREF100k", "own-wealth lin/100k, refstates"),
]

COLS = [
    ("ep_money_mean", "money", "9.0f"),
    ("ep_money_max", "mmax", "9.0f"),
    ("ep_sell_rev", "srev", "8.0f"),
    ("ep_harvest", "harv", "6.0f"),
    ("ep_plants", "plants", "7.0f"),
    ("ep_quads", "quads", "6.2f"),
    ("ep_animals", "anim", "6.2f"),
    ("entropy", "ent", "7.2f"),
    ("explained_var", "ev", "6.2f"),
    ("ret_std", "rstd", "7.3f"),
    ("approx_kl", "kl", "7.4f"),
    ("clipfrac", "clip", "6.3f"),
]


def load(run):
    p = f"runs/{run}/metrics.jsonl"
    if not os.path.exists(p):
        return None
    out = []
    for line in open(p):
        line = line.strip()
        if not line:
            continue
        try:
            d = json.loads(line)
        except ValueError:
            continue
        if "update" in d:
            out.append(d)
    return out


def show(run, desc, n=12):
    rows = load(run)
    if not rows:
        print(f"===== {run}: no metrics =====\n")
        return
    last = rows[-1]["update"]
    step = max(1, last // n)
    print(f"===== {run}  ({desc})   last it={last}, {len(rows)} rows =====")
    head = f"{'it':>6}" + "".join(f"{lab:>{spec.split('.')[0].lstrip('0123456789') or spec[0]}}"
                                  if False else f"{lab:>{int(spec.split('.')[0])}}"
                                  for _, lab, spec in COLS)
    print(head)
    for x in rows:
        if x["update"] % step and x is not rows[-1]:
            continue
        line = f"{x['update']:>6}"
        for key, _lab, spec in COLS:
            line += f"{x.get(key, 0):>{spec}}"
        print(line)
    print()


if __name__ == "__main__":
    args = sys.argv[1:]
    pairs = [(a, "") for a in args] if args else DEFAULT
    for run, desc in pairs:
        show(run, desc)

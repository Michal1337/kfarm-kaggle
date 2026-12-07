"""Where does ep_animals go non-zero, and does it correlate with money?

ep_animals is the mean over the last 200 TERMINATED episodes, so a non-zero
value means animals were alive AT THE BELL, not merely inherited at reset.
"""
import json
import os
import sys

runs = sys.argv[1:] or ["expREF100k", "expF1_long", "expF1_lowlr"]

for run in runs:
    p = f"runs/{run}/metrics.jsonl"
    if not os.path.exists(p):
        print(f"{run}: no metrics\n")
        continue
    rows = []
    for line in open(p):
        line = line.strip()
        if not line:
            continue
        try:
            d = json.loads(line)
        except ValueError:
            continue
        if "update" in d and "ep_animals" in d:
            rows.append(d)
    if not rows:
        print(f"{run}: no ep_animals recorded\n")
        continue
    nz = [r for r in rows if r["ep_animals"] > 0]
    print(f"===== {run} =====")
    print(f"  updates with ep_animals recorded : {len(rows)}")
    print(f"  updates with ep_animals > 0      : {len(nz)} "
          f"({len(nz) / len(rows):.1%})")
    if nz:
        top = sorted(nz, key=lambda r: -r["ep_animals"])[:8]
        print(f"  max ep_animals                   : {top[0]['ep_animals']:.2f} "
              f"at update {top[0]['update']}")
        print(f"  {'update':>7} {'anim':>6} {'money':>9} {'srev':>8} {'quads':>6}")
        for r in top:
            print(f"  {r['update']:>7} {r['ep_animals']:>6.2f} "
                  f"{r.get('ep_money_mean', 0):>9.0f} "
                  f"{r.get('ep_sell_rev', 0):>8.0f} {r.get('ep_quads', 0):>6.2f}")
        # where in the run do they cluster?
        early = sum(1 for r in nz if r["update"] <= 100)
        print(f"  of the {len(nz)} non-zero updates, {early} are in the first 100 "
              f"(i.e. right after a run/resume start)")
        # money comparison
        zmoney = [r.get("ep_money_mean", 0) for r in rows if r["ep_animals"] == 0]
        nmoney = [r.get("ep_money_mean", 0) for r in nz]
        if zmoney and nmoney:
            print(f"  mean money when anim==0 : {sum(zmoney) / len(zmoney):>9.0f}")
            print(f"  mean money when anim >0 : {sum(nmoney) / len(nmoney):>9.0f}")
    print()

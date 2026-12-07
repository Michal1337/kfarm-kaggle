"""What differs on the LADDER between the champion and the newer checkpoints?

Two diseases look identical from a rating: (A) we farm worse off our
self-play tube (our money drops vs strangers), (B) we suppress less (their
money rises). Same strangers, two of our agents, splits them.

Usage: ladder_diagnose.py ladder_games.json
"""
import json
import sys
from collections import defaultdict

rows = json.load(open(sys.argv[1]))
if isinstance(rows, dict):
    rows = rows.get("rows", rows)

LABEL = {  # ladder verdicts
    "submission13.tar.gz": "champ u1350 (1593)",
    "submission16.tar.gz": "champ rerun (1679)",
    "submission23.tar.gz": "refonly u3200 (1250)",
    "submission22.tar.gz": "league u2600 (1180)",
    "submission21.tar.gz": "nosign u2150 (1131)",
    "submission18.tar.gz": "lr3e5 u2462 (1144)",
    "submission19.tar.gz": "h256v3 u1500 (1101)",
    "submission17.tar.gz": "forkA sample2 (957)",
    "submission15.tar.gz": "forkA u3300 (908)",
    "submission20.tar.gz": "last promo (876)",
}
BANDS = [(0, 900), (900, 1200), (1200, 1500), (1500, 9999)]


def band(r):
    for lo, hi in BANDS:
        if lo <= r < hi:
            return f"{lo}-{hi if hi < 9999 else '+'}"
    return "?"


by_sub = defaultdict(list)
for g in rows:
    if g["sub"] in LABEL and g.get("opp_rating"):
        by_sub[g["sub"]].append(g)

print("=== per submission x opponent band: n | win% | my$ | opp$ | margin")
for sub in LABEL:
    gs = by_sub.get(sub)
    if not gs:
        continue
    print(f"\n{LABEL[sub]}  ({len(gs)} games)")
    bb = defaultdict(list)
    for g in gs:
        bb[band(g["opp_rating"])].append(g)
    for b in [f"{lo}-{hi if hi < 9999 else '+'}" for lo, hi in BANDS]:
        x = bb.get(b)
        if not x:
            continue
        w = sum(g["my_money"] > g["opp_money"] for g in x) / len(x)
        mm = sum(g["my_money"] for g in x) / len(x)
        om = sum(g["opp_money"] for g in x) / len(x)
        print(f"  {b:<10} n={len(x):>3}  win={100*w:5.1f}%  my={mm:7.0f}  opp={om:7.0f}  margin={mm-om:+7.0f}")

print("\n=== SAME OPPONENT TEAM, two of our agents (champion = sub13+sub16 pooled)")
champ_by_team = defaultdict(list)
for sub in ("submission13.tar.gz", "submission16.tar.gz"):
    for g in by_sub.get(sub, []):
        champ_by_team[g["opp_team"]].append(g)
for sub in ("submission23.tar.gz", "submission22.tar.gz", "submission21.tar.gz",
            "submission18.tar.gz", "submission15.tar.gz"):
    gs = by_sub.get(sub)
    if not gs:
        continue
    mine = defaultdict(list)
    for g in gs:
        mine[g["opp_team"]].append(g)
    common = [t for t in mine if t in champ_by_team]
    if not common:
        print(f"{LABEL[sub]}: no common opponents")
        continue
    d_my = d_opp = 0.0
    n = 0
    for t in common:
        a = mine[t]; c = champ_by_team[t]
        my_a = sum(g["my_money"] for g in a) / len(a)
        op_a = sum(g["opp_money"] for g in a) / len(a)
        my_c = sum(g["my_money"] for g in c) / len(c)
        op_c = sum(g["opp_money"] for g in c) / len(c)
        d_my += my_a - my_c
        d_opp += op_a - op_c
        n += 1
    print(f"{LABEL[sub]:<24} common teams={n:>3}   "
          f"OUR money vs champ's: {d_my/n:+7.0f}   THEIR money vs vs-champ: {d_opp/n:+7.0f}")
print("\n(negative OUR = we farm worse than the champion against the same stranger;"
      "\n positive THEIR = the stranger does better against us than against the champion)")

"""Exact turn of each land purchase per seat in recorded ladder games.
Usage: quad_turns.py DIR --team NAME"""
import collections
import glob
import json
import statistics as st
import sys

d = sys.argv[1]
team = sys.argv[sys.argv.index("--team") + 1]
res = {"team": collections.defaultdict(list), "opp": collections.defaultdict(list)}
games = 0
for f in sorted(glob.glob(d + "/*.json")):
    j = json.load(open(f, encoding="utf-8"))
    names = [a.get("Name") for a in j["info"]["Agents"]]
    if team not in names:
        continue
    games += 1
    ti = names.index(team)
    got = {0: {}, 1: {}}
    for t, stp in enumerate(j["steps"]):
        farms = stp[0]["observation"]["farms"]
        for s in (0, 1):
            q = len(farms[s].get("unlocked_quadrants", ["NW"]))
            for k in range(2, q + 1):
                got[s].setdefault(k, t)
    for s, who in ((ti, "team"), (1 - ti, "opp")):
        for k in (2, 3, 4):
            res[who][k].append(got[s].get(k))


def fmt(t):
    return "d%02d h%02d (t%d)" % (t // 24, t % 24, t)


print("%d games of %s" % (games, team))
for who in ("team", "opp"):
    print("== %s" % (team if who == "team" else "opponents"))
    for k in (2, 3, 4):
        ts = sorted(x for x in res[who][k] if x is not None)
        n = len(res[who][k])
        if not ts:
            print("  quad %d: never (0/%d)" % (k, n))
            continue
        q = lambda p: ts[min(len(ts) - 1, int(p * len(ts)))]
        print("  quad %d: %d/%d games | min %s  p10 %s  p25 %s  median %s  p75 %s  p90 %s  max %s | sd %.1f turns"
              % (k, len(ts), n, fmt(ts[0]), fmt(q(0.1)), fmt(q(0.25)), fmt(q(0.5)), fmt(q(0.75)), fmt(q(0.9)),
                 fmt(ts[-1]), st.pstdev(ts)))
        hours = collections.Counter(t % 24 for t in ts)
        days = collections.Counter(t // 24 for t in ts)
        print("          by day %s | by hour %s" % (dict(sorted(days.items())), dict(sorted(hours.items()))))
print("QUAD TURNS DONE")

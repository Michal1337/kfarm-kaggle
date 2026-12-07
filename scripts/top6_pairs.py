"""Games in which BOTH seats are listed teams, split by final quads (3-3, 3-4,
4-4, other), per day, with who won the mixed 3-4 games.

Usage: top6_pairs.py TEAMS_JSON DIR [DIR ...] [--ids-out FILE]
  (bc/ladder/<day> directories; --ids-out writes {"3-3": [ids], "3-4": ..., "4-4": ...})
"""
import collections
import glob
import json
import os
import sys
from multiprocessing import Pool


def one(f):
    try:
        j = json.load(open(f, encoding="utf-8"))
    except Exception:
        return None
    names = [a.get("Name") for a in j["info"]["Agents"]]
    farms = j["steps"][-1][0]["observation"]["farms"]
    q = [len(farms[s].get("unlocked_quadrants", ["NW"])) for s in (0, 1)]
    money = [float(farms[s].get("money", 0.0)) for s in (0, 1)]
    return os.path.basename(os.path.dirname(f)), os.path.basename(f), names, q, money


def main():
    argv = sys.argv[1:]
    ids_out = None
    if "--ids-out" in argv:
        k = argv.index("--ids-out")
        ids_out = argv[k + 1]
        argv = argv[:k] + argv[k + 2:]
    teams = set(json.load(open(argv[0], encoding="utf-8")))
    files = []
    for d in argv[1:]:
        files += sorted(glob.glob(d + "/*.json"))
    with Pool(16) as p:
        rows = [r for r in p.map(one, files, chunksize=2) if r]
    per_day = collections.defaultdict(collections.Counter)
    total = collections.Counter()
    mixed_won4 = mixed = 0
    pairs = collections.Counter()
    ids = collections.defaultdict(list)
    for day, fn, names, q, money in rows:
        if not (names[0] in teams and names[1] in teams):
            continue
        a, b = sorted(q)
        key = "%d-%d" % (a, b) if (a, b) in ((3, 3), (3, 4), (4, 4)) else "other (%d-%d)" % (a, b)
        per_day[day][key] += 1
        total[key] += 1
        ids[key].append(fn)
        pairs[tuple(sorted(names))] += 1
        if (a, b) == (3, 4):
            mixed += 1
            s4 = 0 if q[0] == 4 else 1
            mixed_won4 += money[s4] > money[1 - s4]
    print("%d episode files; games with both seats in %s:" % (len(rows), sorted(teams)))
    keys = ["3-3", "3-4", "4-4"] + sorted(k for k in total if k.startswith("other"))
    for day in sorted(per_day):
        c = per_day[day]
        print("  %-12s total %4d   " % (day, sum(c.values())) + "   ".join("%s %d" % (k, c[k]) for k in keys))
    print("  %-12s total %4d   " % ("ALL", sum(total.values())) + "   ".join("%s %d" % (k, total[k]) for k in keys))
    print("  3-4 games won by the 4-quad seat: %d of %d" % (mixed_won4, mixed))
    print("  games per pairing: " + ", ".join("%s v %s %d" % (x, y, n) for (x, y), n in pairs.most_common()))
    if ids_out:
        json.dump({k: sorted(int(f.split(".")[0]) for f in v) for k, v in ids.items()},
                  open(ids_out, "w"), indent=1)
        print("ids written to %s" % ids_out)
    print("TOP6 PAIRS DONE")


if __name__ == "__main__":
    main()

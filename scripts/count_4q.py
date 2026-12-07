"""Per ladder day: games where at least one seat ends with 4 quads (and both),
how the 4-quad seat did, and which teams play 4 quads.
Usage: count_4q.py DIR [DIR ...]   (bc/ladder/<day> directories)"""
import collections
import glob
import json
import sys
from multiprocessing import Pool


def one(f):
    j = json.load(open(f, encoding="utf-8"))
    names = [a.get("Name") for a in j["info"]["Agents"]]
    last = j["steps"][-1]
    farms = last[0]["observation"]["farms"]
    q = [len(farms[s].get("unlocked_quadrants", ["NW"])) for s in (0, 1)]
    money = [float(farms[s].get("money", 0.0)) for s in (0, 1)]
    return names, q, money


def main():
    for d in sys.argv[1:]:
        files = sorted(glob.glob(d + "/*.json"))
        if not files:
            print("%s: no episodes" % d)
            continue
        with Pool(16) as p:
            rows = p.map(one, files, chunksize=4)
        n = len(rows)
        any4 = both4 = one4 = one4_won = 0
        seats4 = seats = 0
        m4, mo = [], []
        teams4 = collections.Counter()
        teams_all = collections.Counter()
        for names, q, money in rows:
            for s in (0, 1):
                seats += 1
                teams_all[names[s]] += 1
                if q[s] == 4:
                    seats4 += 1
                    teams4[names[s]] += 1
                    m4.append(money[s])
                else:
                    mo.append(money[s])
            if q[0] == 4 or q[1] == 4:
                any4 += 1
            if q[0] == 4 and q[1] == 4:
                both4 += 1
            if (q[0] == 4) != (q[1] == 4):
                one4 += 1
                s4 = 0 if q[0] == 4 else 1
                one4_won += money[s4] > money[1 - s4]
        avg = lambda xs: sum(xs) / len(xs) if xs else float("nan")
        print("== %s: %d games" % (d, n))
        print("  at least one seat on 4 quads: %d (%.1f%%)   both seats: %d   exactly one: %d"
              % (any4, 100.0 * any4 / n, both4, one4))
        print("  4-quad seats: %d of %d   won %d of %d one-sided 4-quad games (%.1f%%)"
              % (seats4, seats, one4_won, one4, 100.0 * one4_won / max(one4, 1)))
        print("  mean final money: 4-quad seats %.0f   other seats %.0f" % (avg(m4), avg(mo)))
        print("  teams with 4-quad seats (4q seats / seats that day): " + ", ".join(
            "%s %d/%d" % (t, c, teams_all[t]) for t, c in teams4.most_common(12)))
    print("COUNT 4Q DONE")


if __name__ == "__main__":
    main()

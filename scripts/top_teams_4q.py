"""Per team, from ladder episode files: how often a seat ends on 4 quads, the
day the 4th quad (always SE: LAND_ORDER NE, SW, SE) was bought, and how much
of it is USED -- SE tiles with crops / structures / animals at day ends --
next to final money and the share of games won.

Usage: top_teams_4q.py TEAMS_JSON DIR [DIR ...]
  TEAMS_JSON: [{"teamName": ...}, ...] (leaderboard order); other teams are
  pooled as "(rest)". DIRs: bc/ladder/<day> or bc/ladder/sub_<id>.
"""
import collections
import glob
import json
import sys
from multiprocessing import Pool

BUCKETS = ((10, 16), (16, 21), (21, 26), (26, 30))     # day ranges, end-exclusive


def se_use(farm):
    crops = struct = anim = 0
    for y in range(5, 10):
        for x in range(5, 10):
            t = farm["tiles"][y][x]
            if not t:
                continue
            k = t.get("kind")
            if k == "PLANT":
                crops += 1
            elif k in ("COOP", "PASTURE"):
                struct += 1
                anim += "animal" in t
    return crops, struct, anim


def one(f):
    try:
        j = json.load(open(f, encoding="utf-8"))
    except Exception:
        return None
    names = [a.get("Name") for a in j["info"]["Agents"]]
    steps = j["steps"]
    last = steps[-1][0]["observation"]["farms"]
    q = [len(last[s].get("unlocked_quadrants", ["NW"])) for s in (0, 1)]
    money = [float(last[s].get("money", 0.0)) for s in (0, 1)]
    day4 = [None, None]
    use = [[[0, 0, 0, 0] for _ in BUCKETS] for _ in (0, 1)]    # crops, struct, anim, n
    for t in range(23, len(steps), 24):                            # day ends
        d = t // 24
        farms = steps[t][0]["observation"]["farms"]
        for s in (0, 1):
            if day4[s] is None and len(farms[s].get("unlocked_quadrants", [])) >= 4:
                day4[s] = d
            if day4[s] is None:
                continue
            for b, (lo, hi) in enumerate(BUCKETS):
                if lo <= d < hi:
                    c, st, an = se_use(farms[s])
                    u = use[s][b]
                    u[0] += c; u[1] += st; u[2] += an; u[3] += 1
    return names, q, money, day4, use


def main():
    top = [t["teamName"] for t in json.load(open(sys.argv[1], encoding="utf-8"))]
    files = []
    for d in sys.argv[2:]:
        files += sorted(glob.glob(d + "/*.json"))
    with Pool(16) as p:
        rows = [r for r in p.map(one, files, chunksize=2) if r]
    agg = collections.defaultdict(lambda: {"seats": 0, "q4": 0, "won": 0, "money": 0.0,
                                           "day4": [], "use": [[0, 0, 0, 0] for _ in BUCKETS]})
    for names, q, money, day4, use in rows:
        for s in (0, 1):
            k = names[s] if names[s] in top else "(rest)"
            a = agg[k]
            a["seats"] += 1
            a["money"] += money[s]
            a["won"] += money[s] > money[1 - s]
            if q[s] >= 4:
                a["q4"] += 1
            if day4[s] is not None:
                a["day4"].append(day4[s])
            for b in range(len(BUCKETS)):
                for i in range(4):
                    a["use"][b][i] += use[s][b][i]
    print("%d episode files, %d seats" % (len(rows), 2 * len(rows)))
    print("SE (4th quad) tiles per seat-day-end among seats that own it: crops / structures / with animal")
    hdr = "   ".join("days %d-%d" % (lo, hi - 1) for lo, hi in BUCKETS)
    print("%-24s %6s %7s %7s %9s %7s   %s" % ("team", "seats", "4q%", "won%", "money", "day4", hdr))
    for k in top + ["(rest)"]:
        if k not in agg:
            print("%-24s %6d" % (k[:24], 0))
            continue
        a = agg[k]
        n = a["seats"]
        d4 = sum(a["day4"]) / len(a["day4"]) if a["day4"] else float("nan")
        cells = []
        for u in a["use"]:
            m = max(u[3], 1)
            cells.append("%5.2f %5.2f %5.2f" % (u[0] / m, u[1] / m, u[2] / m))
        print("%-24s %6d %6.1f%% %6.1f%% %9.0f %7.2f   %s" % (
            k[:24], n, 100.0 * a["q4"] / n, 100.0 * a["won"] / n, a["money"] / n, d4,
            "   ".join(cells)))
    print("TOP TEAMS 4Q DONE")


if __name__ == "__main__":
    main()

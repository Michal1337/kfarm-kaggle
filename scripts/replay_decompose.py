"""What does a team do differently? Replay ladder episodes exactly and compare.

Each recorded episode is replayed through our engine port (bit-exact with the
official one) with the recorded actions; the replay's final money is checked
against the recorded rewards. Every executed market fill goes through
`_commit_unit` at its quoted price, so units and revenue per seat, product and
step are exact, as are seed / animal / product buys; hires and land come from
money deltas around `_do_hire` / `_do_buy_land`.

Per seat it records: final money, win, revenue and units per product, the
time-mean market price per product, spend by kind, seeds and animals bought,
hires per day, the day each quadrant was bought, and sales by hour and by
5-day block. Seats of the FOCUS team are compared with their opponents.

Usage: replay_decompose.py --list eps.txt --team DSM [--out rows.json] [--workers 16]
"""
import argparse
import json
import os
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import kfarm.engine as E
from kfarm.constants import PRODUCTS

DAYS = 30


def replay(path):
    try:
        d = json.load(open(path, encoding="utf-8"))
    except Exception as exc:
        return {"path": path, "error": "load: %s" % exc}
    info = d.get("info", {})
    names = info.get("TeamNames") or ["?", "?"]
    eng = E.Engine(seed=int(info["seed"]))
    seat = [dict(rev=defaultdict(float), units=defaultdict(int), spend=defaultdict(float),
                 seeds=defaultdict(int), animals=defaultdict(int), buys=defaultdict(int),
                 hires=[0] * DAYS, land_day=[], hour_units=[0] * 24, block_units=[0] * 6,
                 block_rev=[0.0] * 6) for _ in range(2)]
    price_sum = defaultdict(float)
    n_price = 0
    cur = {"t": 0}
    orig_commit = E._commit_unit

    def commit(op, item, price, farm, private, market, cap=100):
        ok = orig_commit(op, item, price, farm, private, market, cap)
        if ok:
            s = seat[0 if farm is eng.farms[0] else 1]
            t = cur["t"]
            if op == "SELL":
                s["rev"][item] += price
                s["units"][item] += 1
                s["hour_units"][t % 24] += 1
                b = min((t // 24) // 5, 5)
                s["block_units"][b] += 1
                s["block_rev"][b] += price
            elif op == "BUY_SEED":
                s["seeds"][item] += 1
                s["spend"]["seeds"] += price
            elif op == "BUY_ANIMAL":
                s["animals"][item] += 1
                s["spend"]["animals"] += price
            elif op == "BUY_PRODUCT":
                s["buys"][item] += 1
                s["spend"]["buy_" + item.lower()] += price
        return ok

    orig_hire, orig_land = E.Engine._do_hire, E.Engine._do_buy_land

    def hire(self, farm, private):
        m = farm["money"]
        orig_hire(self, farm, private)
        if farm["money"] < m:
            s = seat[0 if farm is self.farms[0] else 1]
            s["spend"]["hires"] += m - farm["money"]
            s["hires"][min(cur["t"] // 24, DAYS - 1)] += 1

    def land(self, farm):
        m = farm["money"]
        orig_land(self, farm)
        if farm["money"] < m:
            s = seat[0 if farm is self.farms[0] else 1]
            s["spend"]["land"] += m - farm["money"]
            s["land_day"].append(cur["t"] // 24)

    E._commit_unit = commit
    eng._do_hire = hire.__get__(eng)
    eng._do_buy_land = land.__get__(eng)
    try:
        steps = d["steps"]
        for t in range(1, len(steps)):
            cur["t"] = t - 1
            for p in PRODUCTS:
                price_sum[p] += E.market_price(p, eng.market["inventory"][p], eng.market.get("params"))
            n_price += 1
            eng.step([steps[t][0].get("action") or {}, steps[t][1].get("action") or {}])
    finally:
        E._commit_unit = orig_commit
    rec = d.get("rewards") or [None, None]
    ours = eng.rewards
    exact = all(r is not None and o is not None and abs(float(r) - float(o)) < 1e-6
                for r, o in zip(rec, ours))
    out = []
    for i in range(2):
        s = seat[i]
        out.append({
            "ep": info.get("EpisodeId"), "seat": i, "team": names[i], "opp": names[1 - i],
            "money": ours[i], "opp_money": ours[1 - i], "exact": exact,
            "rev": dict(s["rev"]), "units": dict(s["units"]), "spend": dict(s["spend"]),
            "seeds": dict(s["seeds"]), "animals": dict(s["animals"]), "buys": dict(s["buys"]),
            "hires": s["hires"], "land_day": s["land_day"], "hour_units": s["hour_units"],
            "block_units": s["block_units"], "block_rev": s["block_rev"],
            "mkt": {p: price_sum[p] / max(1, n_price) for p in PRODUCTS},
            "quads_final": len(eng.farms[i]["unlocked_quadrants"]),
        })
    return {"path": path, "seats": out}


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else 0.0


def report(rows, team):
    focus = [r for r in rows if r["team"] == team]
    opp = [r for r in rows if r["opp"] == team]
    if not focus:
        print("no seats for", team)
        return
    print("\n##### %s: %d seats (opponents' seats: %d)" % (team, len(focus), len(opp)))
    for name, g in ((team, focus), ("their opponents", opp)):
        w = mean(1.0 if r["money"] > r["opp_money"] else 0.0 for r in g)
        rev = mean(sum(r["rev"].values()) for r in g)
        print("%-16s win %.1f%%  money %8.0f  revenue %8.0f  spend: seeds %6.0f animals %6.0f hires %6.0f land %6.0f wheat %5.0f fert %5.0f"
              % (name, 100 * w, mean(r["money"] for r in g), rev,
                 mean(r["spend"].get("seeds", 0) for r in g), mean(r["spend"].get("animals", 0) for r in g),
                 mean(r["spend"].get("hires", 0) for r in g), mean(r["spend"].get("land", 0) for r in g),
                 mean(r["spend"].get("buy_wheat", 0) for r in g), mean(r["spend"].get("buy_fertilizer", 0) for r in g)))
    print("\nper product, per game:   units / revenue / $ per unit / timing (= $/u over the game's mean market price)")
    print("%-11s | %-34s | %-34s" % ("product", team, "opponents"))
    for p in PRODUCTS:
        cells = []
        for g in (focus, opp):
            u = mean(r["units"].get(p, 0) for r in g)
            rv = mean(r["rev"].get(p, 0) for r in g)
            pu = rv / u if u else 0.0
            mk = mean(r["mkt"][p] for r in g)
            cells.append("%6.1f %8.0f %6.1f %5.2f" % (u, rv, pu, pu / mk if mk else 0))
        print("%-11s | %s | %s" % (p, cells[0], cells[1]))
    print("\nbought per game: seeds / animals")
    for name, g in ((team, focus), ("opponents", opp)):
        sd = defaultdict(float)
        an = defaultdict(float)
        for r in g:
            for k, v in r["seeds"].items():
                sd[k] += v / len(g)
            for k, v in r["animals"].items():
                an[k] += v / len(g)
        print("  %-12s seeds %s | animals %s" % (name, {k: round(v, 1) for k, v in sorted(sd.items())},
                                                 {k: round(v, 1) for k, v in sorted(an.items())}))
    print("\nland and hands")
    for name, g in ((team, focus), ("opponents", opp)):
        q = defaultdict(list)
        for r in g:
            for j, dd in enumerate(r["land_day"]):
                q[j].append(dd)
        land = "  ".join("quad %d: %3.0f%% of games, day %.1f" % (j + 2, 100 * len(q[j]) / len(g), mean(q[j]))
                         for j in sorted(q))
        hires = [mean(r["hires"][dd] for r in g) for dd in range(DAYS)]
        print("  %-12s %s" % (name, land))
        print("  %-12s hires/day d0-9 %s  d10-19 %s  d20-29 %s  total %.1f"
              % ("", " ".join("%.1f" % h for h in hires[:10]), " ".join("%.1f" % h for h in hires[10:20]),
                 " ".join("%.1f" % h for h in hires[20:]), sum(hires)))
    print("\nsales by 5-day block: units / revenue per game")
    for name, g in ((team, focus), ("opponents", opp)):
        print("  %-12s %s" % (name, "  ".join("d%d-%d %5.0f/%6.0f" % (5 * b, 5 * b + 4, mean(r["block_units"][b] for r in g),
                                                                         mean(r["block_rev"][b] for r in g)) for b in range(6))))
    print("\nshare of units sold by hour of day (%)")
    for name, g in ((team, focus), ("opponents", opp)):
        tot = [sum(r["hour_units"][h] for r in g) for h in range(24)]
        s = max(1, sum(tot))
        print("  %-12s %s" % (name, " ".join("%2.0f" % (100 * x / s) for x in tot)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", required=True)
    ap.add_argument("--team", required=True, action="append")
    ap.add_argument("--out", default=None)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    paths = [p.strip() for p in open(a.list) if p.strip()]
    rows, bad, errors = [], 0, 0
    with ProcessPoolExecutor(a.workers) as ex:
        for res in ex.map(replay, paths, chunksize=4):
            if "error" in res:
                errors += 1
                continue
            for r in res["seats"]:
                rows.append(r)
            if not res["seats"][0]["exact"]:
                bad += 1
    print("episodes %d, replayed %d, load errors %d, replays NOT matching recorded money: %d"
          % (len(paths), len(rows) // 2, errors, bad))
    if a.out:
        json.dump(rows, open(a.out, "w"))
    for t in a.team:
        report([r for r in rows if r["exact"]], t)
    print("DECOMPOSE DONE")


if __name__ == "__main__":
    main()

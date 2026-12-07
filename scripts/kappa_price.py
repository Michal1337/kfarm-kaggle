"""Price a dollar MOVED from cash into an asset, per day.

The first fit (M ~ cash + capital + inventory) had two faults. Cash alone
barely varies on the opening days, so its slope -- the denominator of every
kappa -- came out at 84 one day and -0.73 the next, and the ratios built on
it were noise. And it controlled for INVENTORY, which is exactly the channel
a quad pays through: land -> crops -> goods -> money. Holding the goods fixed
closes the path you are trying to measure, so capital's coefficient goes
negative by construction.

Both are fixed by re-parameterising on total wealth. With

    M ~ a*W + b_land*land + b_live*live + b_crops*crops [+ b_inv*inv]

and W = cash + land + live + crops + inv, the cash coefficient is 'a' and
each asset's is 'a + b_x'. So b_x IS the answer to "I moved one dollar out
of the wallet into x": the extra final money it returns over leaving it in
cash. And the denominator is now the return on TOTAL WEALTH, which differs
hugely across players from day one, so it is identified where cash was not.

    kappa_x = 1 + b_x / a

Two variants, and the difference between them is the whole point:

  VALUE  controls inventory. This is E[final money | state] -- correct
         values, but it prices a purchase at its cost and pays the return
         out later through the inventory term. Right answer, wrong timing.
  PRICE  omits inventory, so a dollar of land is credited with the goods it
         goes on to produce. This is the total effect -- what buying is
         actually worth on the step you buy it.

Usage: kappa_price.py --rows kappa_rows.tsv --out kappa_price.json
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kappa_fit import demean, ols        # noqa: E402  (pure python, no torch)

D = 30


def run(by_day, labels, cols, out, name):
    """labels[0] is always wealth; the rest are the assets being priced."""
    print(f"\n=== {name}   M ~ " + " + ".join(labels))
    print("  b_x = extra final money per dollar moved OUT OF CASH into x")
    print("  kappa_x = 1 + b_x/a   (a = return on a dollar of wealth held "
          "as cash)")
    head = " day        a +- se " + "".join(f"{'b_' + l:>15}" for l in
                                            labels[1:])
    head += "  |" + "".join(f"{'k_' + l:>8}" for l in labels[1:]) + "     R2"
    print(head)
    for day in range(1, D):
        raw = [(r[0],) + tuple(c(r) for c in cols) + (r[7],)
               for r in by_day.get(day, [])]
        if len(raw) < 200:
            continue
        dm = demean(raw, len(cols) + 1)
        fit = ols([r[:-1] for r in dm], [r[-1] for r in dm])
        if not fit:
            continue
        w, se, r2, n = fit
        a = w[0]
        line = f" {day:3d}  {a:7.3f}+-{se[0]:5.3f} " + "".join(
            f"{w[i]:9.2f}+-{se[i]:4.2f}" for i in range(1, len(labels)))
        if a > 0.15 and se[0] < a:
            ks = {labels[i]: 1.0 + w[i] / a for i in range(1, len(labels))}
            line += "  |" + "".join(f"{ks[l]:8.2f}" for l in labels[1:])
            out.setdefault(name, {})[day] = {
                "kappa": ks, "a": a, "a_se": se[0],
                "se": {labels[i]: se[i] / a for i in range(1, len(labels))},
                "r2": r2, "n": n}
        else:
            line += "  |" + "".join("       -" for _ in labels[1:])
        print(line + f" {r2:6.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", default="kappa_rows.tsv")
    ap.add_argument("--out", default="kappa_price.json")
    args = ap.parse_args()

    by_day = defaultdict(list)
    n = 0
    for ln in open(args.rows, encoding="utf-8"):
        p = ln.rstrip("\n").split("\t")
        if len(p) != 8:
            continue
        # player, day, cash, land, live, crops, inv, M
        r = (p[0], int(p[1])) + tuple(map(float, p[2:]))
        by_day[r[1]].append(r)
        n += 1
    print(f"{n} seat-day rows, "
          f"{len({r[0] for v in by_day.values() for r in v})} players")

    W = lambda r: r[2] + r[3] + r[4] + r[5] + r[6]           # noqa: E731
    CAP = lambda r: r[3] + r[4] + r[5]                       # noqa: E731
    LAND, LIVE, CROP, INV = (lambda r: r[3], lambda r: r[4],
                             lambda r: r[5], lambda r: r[6])

    out = {}
    run(by_day, ["wealth", "capital", "inventory"], [W, CAP, INV],
        out, "VALUE-headline")
    run(by_day, ["wealth", "capital"], [W, CAP], out, "PRICE-headline")
    run(by_day, ["wealth", "land", "livestock", "crops"],
        [W, LAND, LIVE, CROP], out, "PRICE-breakdown")
    # Priced ALONE against wealth. In the joint fit above, land is held to
    # fixed crops and livestock -- but a quad pays precisely by carrying
    # more of them, so that fit blocks land's channel exactly as the VALUE
    # fit blocked capital's. One asset at a time is the only honest price.
    for lab, col in (("land", LAND), ("livestock", LIVE), ("crops", CROP),
                     ("inventory", INV)):
        run(by_day, ["wealth", lab], [W, col], out, f"SOLO-{lab}")

    json.dump(out, open(args.out, "w"), indent=1)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()

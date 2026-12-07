"""What does a reference agent's economy actually look like?

Parses recorded official-engine episodes and reports, for the TOP agents:
  - final money
  - market PRICE trajectory per product (does nobody-sells -> price explode?)
  - units sold and revenue per product
  - animals placed / hands over the game
Answers: where do the 109-126k banks come from?

Usage: ref_econ.py <episode_dir> [n_episodes]
"""
import glob
import pickle
import sys
from collections import defaultdict

EP_DIR = sys.argv[1]
LIMIT = int(sys.argv[2]) if len(sys.argv) > 2 else 6
PRODUCTS = ["WHEAT", "CARROT", "TOMATO", "STRAWBERRY", "MELON",
            "EGG", "MILK", "WOOL", "FERTILIZER"]


def plain(x):
    if hasattr(x, "items"):
        return {k: plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    return x


files = sorted(glob.glob(EP_DIR + "/*.pkl"))[:LIMIT]
print("episodes found: %d (using %d)" % (len(glob.glob(EP_DIR + "/*.pkl")), len(files)))
for f in files:
    with open(f, "rb") as fh:
        ep = pickle.load(fh)
    steps = ep["steps"]
    name = f.split("/")[-1]
    print("\n===== %s : %d turns =====" % (name, len(steps)))
    first = plain(steps[0][0]["obs"])
    if not isinstance(first, dict):
        print("  obs not a dict:", type(first)); continue
    print("  obs keys:", sorted(first.keys())[:14])
    # price trajectory
    def prices_at(i):
        o = plain(steps[i][0]["obs"])
        m = o.get("market") or {}
        return m.get("prices") or {}
    idxs = [i for i in (0, len(steps)//4, len(steps)//2, 3*len(steps)//4, len(steps)-1)]
    p0 = prices_at(0)
    if p0:
        print("  %-11s %s" % ("product", " ".join("%9s" % ("t%d" % i) for i in idxs)))
        for prod in PRODUCTS:
            row = " ".join("%9s" % prices_at(i).get(prod, "-") for i in idxs)
            print("  %-11s %s" % (prod, row))
    # sells + animals from actions/farm
    sold = defaultdict(int)
    for st in steps:
        act = plain(st[0].get("action"))
        if isinstance(act, dict):
            for o in (act.get("market") or []):
                if isinstance(o, list) and o and o[0] == "SELL":
                    sold[o[1]] += int(o[2]) if len(o) > 2 else 1
    if sold:
        print("  units SOLD by seat0:", dict(sold))
    last = plain(steps[-1][0]["obs"])
    for key in ("farms", "players", "farm"):
        if key in last:
            print("  final[%s] sample:" % key, str(last[key])[:300])
            break
    print("  final reward seat0:", steps[-1][0].get("reward"))

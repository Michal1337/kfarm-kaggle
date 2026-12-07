"""Reassemble fanned-out pair results into the round-robin table.
Usage: h2h_collate.py <glob of pair .out files>"""
import glob, re, sys
from collections import defaultdict
score, played, rows = defaultdict(float), defaultdict(int), []
for f in sorted(glob.glob(sys.argv[1])):
    for ln in open(f):
        m = re.match(r"^(\S+) vs (\S+)\s+([\d.]+)\s+(\d+)\s+(\d+)\s*$", ln)
        if m:
            a, b, wr, ma, mb = m.group(1), m.group(2), float(m.group(3)), int(m.group(4)), int(m.group(5))
            rows.append((a, b, wr, ma, mb)); score[a] += wr / 100; score[b] += 1 - wr / 100; played[a] += 1; played[b] += 1
print("%d pairs" % len(rows))
print(f"{'pair':<28} {'A win%':>8} {'A money':>10} {'B money':>10}")
for a, b, wr, ma, mb in rows:
    print(f"{a + ' vs ' + b:<28} {wr:8.1f} {ma:10d} {mb:10d}")
print(f"\n{'checkpoint':<28} {'mean win% vs field':>20}")
for n in sorted(score, key=lambda n: -score[n] / max(1, played[n])):
    print(f"{n:<28} {100 * score[n] / max(1, played[n]):20.1f}")

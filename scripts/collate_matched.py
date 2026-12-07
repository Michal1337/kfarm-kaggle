"""Collate cluster/matched_h2h_*.out into one table per matched update.

Columns: ch8 vs noch8 (ch8 win%), ch8 vs l99 (ch8 win%), noch8 vs l99
(noch8 win%), and each side's money in the ch8/noch8 game. Blank where
l99_h64 has no snapshot (its run stopped at u2763).
"""
import glob, re, sys

rows = {}
for f in glob.glob("cluster/matched_h2h_*.out"):
    txt = open(f).read()
    m = re.search(r"matched update (\d+)", txt)
    if not m or "DONE" not in txt or "win%" not in txt:
        continue
    u = int(m.group(1))
    r = rows.setdefault(u, {})
    for pair in re.finditer(r"^(\S+) vs (\S+)\s+([\d.]+)\s+(\d+)\s+(\d+)", txt, re.M):
        a, b, w, ma, mb = pair.groups()
        key = (a.split("_u")[0], b.split("_u")[0])
        r[key] = (float(w), int(ma), int(mb))

print("%6s | %14s | %12s | %12s | %10s %10s" % ("update", "ch8 vs noch8", "ch8 vs l99", "noch8 vs l99", "ch8 $", "noch8 $"))
print("-" * 76)
for u in sorted(rows):
    r = rows[u]
    cn = r.get(("ch8", "noch8")); cl = r.get(("ch8", "l99")); nl = r.get(("noch8", "l99"))
    print("%6d | %14s | %12s | %12s | %10s %10s" % (
        u, "%.1f" % cn[0] if cn else "", "%.1f" % cl[0] if cl else "", "%.1f" % nl[0] if nl else "",
        "%d" % cn[1] if cn else "", "%d" % cn[2] if cn else ""))
missing = [u for u in range(500, 8000, 500) if u not in rows]
if missing:
    print("no result for:", missing)

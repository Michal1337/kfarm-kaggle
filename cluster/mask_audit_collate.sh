#!/bin/sh
#SBATCH -A your-account
#SBATCH -p short
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH -t 00:05:00
#SBATCH --output=cluster/mask_audit_table.txt
cd /path/to/work/kaggle-farm
python3 - <<'PY'
import glob, re
from collections import Counter
lost, dis, waste, right, steps = Counter(), Counter(), Counter(), Counter(), 0
ex = {}
for f in sorted(glob.glob("cluster/mask_audit_18090[89]*.out")):
    s = open(f).read()
    if "DONE" not in s: print("incomplete:", f); continue
    m = re.search(r"unit-steps audited: (\d+)", s); steps += int(m.group(1)) if m else 0
    sec = s.split("===")
    def block(title):
        for i, t in enumerate(sec):
            if title in t: return sec[i + 1]
        return ""
    for ln in block("lost options").splitlines():
        m = re.match(r"\s+(\S+)\s+on\s+(\S+)\s+tile:\s+(\d+) times\s+(e\.g\..*)", ln)
        if m: lost[(m.group(1), m.group(2))] += int(m.group(3)); ex.setdefault((m.group(1), m.group(2)), m.group(4))
    for ln in block("disagreements").splitlines():
        m = re.match(r"\s+(\S+)\s+allowed only by the (\w+) mask: (\d+)", ln)
        if m: dis[(m.group(1), m.group(2))] += int(m.group(3))
    for ln in block("wasted-turn").splitlines():
        m = re.match(r"\s+(\S+)\s+(\d+)$", ln)
        if m: waste[m.group(1)] += int(m.group(2))
    for part in block("correctly so").replace("\n", " ").split(","):
        m = re.match(r"\s*(\S+):(\d+)", part)
        if m: right[m.group(1)] += int(m.group(2))
print("unit-steps audited across games:", steps)
print("\n=== MASKED BY THE TRAINING MASK, BUT THE ENGINE APPLIES IT (lost options) ===")
print("  none" if not lost else "")
for (op, k), n in sorted(lost.items(), key=lambda kv: -kv[1]): print("  %-22s on %-8s tile: %6d   %s" % (op, k, n, ex[(op, k)]))
print("\n=== training mask vs deploy mask disagreements ===")
print("  none" if not dis else "")
for (op, side), n in sorted(dis.items(), key=lambda kv: -kv[1]): print("  %-22s allowed only by the %s mask: %d" % (op, side, n))
print("\n=== legal but the engine no-ops it (wasted-turn options) ===")
for op, n in sorted(waste.items(), key=lambda kv: -kv[1])[:12]: print("  %-22s %d" % (op, n))
print("\n=== masked and correctly so, top verbs ===")
print("  " + ", ".join("%s:%d" % kv for kv in sorted(right.items(), key=lambda kv: -kv[1])[:12]))
print("COLLATE DONE")
PY

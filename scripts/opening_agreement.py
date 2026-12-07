"""Is the opening one SCRIPT, or just one DESTINATION?

We know the OUTCOME converges: across top-quartile ladder games the spread in
total wealth bottoms at cv 0.034 on day 5. That says strong games arrive at
nearly the same day-5 farm. It does NOT say they get there the same way, and
the difference decides how to build an opening book:

  actions agree      -> replay one fixed sequence
  only states agree  -> target the day-7 STATE, or keep a small book

Two measurements over the top quartile:

 1. AGREEMENT, per turn. Share of games playing the modal action at turn t
    (loose), and the share still matching the modal PREFIX from turn 0
    (strict -- this is what "one script" actually requires).
 2. The day-7 STATE spread the script would have to hit.

Usage: opening_agreement.py <ep_dir> [n_scan] [pct] [until_turn]
"""
import glob
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

EP_DIR = sys.argv[1] if len(sys.argv) > 1 else "bc/ladder"
N_SCAN = int(sys.argv[2]) if len(sys.argv) > 2 else 1500
PCT = float(sys.argv[3]) if len(sys.argv) > 3 else 0.75
UNTIL = int(sys.argv[4]) if len(sys.argv) > 4 else 168        # end of day 6
RE_R = re.compile(r'"rewards":\s*\[([0-9.eE+-]+),\s*([0-9.eE+-]+)\]')


def final_rewards(path):
    try:
        with open(path, encoding="utf-8") as fh:
            m = RE_R.search(fh.read(65536))
        return (float(m.group(1)), float(m.group(2))) if m else None
    except Exception:
        return None


files = sorted(glob.glob(f"{EP_DIR}/**/*.json", recursive=True))
scored = []
for f in files:
    r = final_rewards(f)
    if r:
        scored.append((f, r))
    if len(scored) >= N_SCAN:
        break
cut = sorted(max(r) for _, r in scored)[int(len(scored) * PCT)]
top = [(f, r) for f, r in scored if max(r) >= cut]
print(f"{len(scored)} scanned, {len(top)} top-quartile (final money >= {cut:.0f})",
      flush=True)

# ---- 1. action agreement over the opening --------------------------------
per_turn = [Counter() for _ in range(UNTIL)]
seqs = []
for n, (path, rw) in enumerate(top):
    try:
        steps = json.load(open(path, encoding="utf-8"))["steps"]
    except Exception:
        continue
    s = 0 if rw[0] >= rw[1] else 1                 # the seat that WON
    seq = []
    for t in range(UNTIL):
        if t + 1 >= len(steps):
            break
        a = steps[t + 1][s].get("action")
        key = json.dumps(a, sort_keys=True, separators=(",", ":")) if a is not None else "null"
        seq.append(key)
        per_turn[t][key] += 1
    if len(seq) == UNTIL:
        seqs.append(seq)
    if (n + 1) % 100 == 0:
        print(f"  {n+1}/{len(top)} episodes", flush=True)

print(f"\nwinning-seat openings compared: {len(seqs)}\n")
print(f"{'day':>4} {'turns':>7} {'modal action share':>19} {'still on modal prefix':>22}")
alive = list(range(len(seqs)))
prefix_by_day = {}
for t in range(UNTIL):
    if alive:
        c = Counter(seqs[i][t] for i in alive)
        best, _ = c.most_common(1)[0]
        alive = [i for i in alive if seqs[i][t] == best]
    if (t + 1) % 24 == 0:
        d = t // 24
        share = sum(per_turn[x].most_common(1)[0][1] / max(sum(per_turn[x].values()), 1)
                    for x in range(d * 24, t + 1)) / 24
        prefix_by_day[d] = len(alive)
        print(f"{d:>4} {d*24:>3}-{t:<3} {100*share:>18.1f}% "
              f"{len(alive):>10} / {len(seqs)} ({100*len(alive)/max(len(seqs),1):.1f}%)")

# how many DISTINCT actions appear at each turn -- the branching factor
br = [len(per_turn[t]) for t in range(UNTIL)]
print(f"\ndistinct actions per turn: median {sorted(br)[len(br)//2]}, "
      f"min {min(br)}, max {max(br)}")
uniq_full = len({tuple(s) for s in seqs})
print(f"distinct full openings (turns 0-{UNTIL-1}): {uniq_full} of {len(seqs)}")

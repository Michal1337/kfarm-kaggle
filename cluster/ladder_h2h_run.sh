#!/bin/sh
# Within-run ladder for drop_cap: the last PROMOTED checkpoint at or before
# each thousand updates, played round-robin, so the gain per thousand is a
# win rate rather than a promotion count. Promotion updates are recovered
# from the eval lines of each job log (evals every 50 from the job's resume
# point), so a collapse step is never picked. 4096 games per pair.
#SBATCH -A your-account
#SBATCH -p hopper
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH -t 04:00:00
#SBATCH --output=cluster/ladder_h2h_%j.out
cd /path/to/work/kaggle-farm
export PYTHONUNBUFFERED=1
V=/path/to/work/envs/venv-bw/bin/python
CK=$($V - <<'PY'
import re, os, glob
# (log, update the job resumed at)
jobs = [("cluster/drop_cap_1808780.out", 0), ("cluster/drop_cap_1809074.out", 3400),
        ("cluster/drop_cap_1809142.out", 5700), ("cluster/drop_cap_1809247.out", 8550),
        ("cluster/drop_cap_1809360.out", 9900)]
promoted = {}
for f, base in jobs:
    if not os.path.exists(f): continue
    n = 0
    for ln in open(f):
        if ln.startswith("eval:"):
            n += 1
            if "PROMOTED" in ln: promoted[base + 50 * n] = True
ups = sorted(promoted)
picks = []
for k in list(range(5000, 11000, 1000)) + [max(ups)]:
    cands = [u for u in ups if u <= k and os.path.exists("runs/bc6_ch8_drop_cap/checkpoint_%06d.pt" % u)]
    if cands and cands[-1] not in [p for _, p in picks]:
        picks.append((k, cands[-1]))
print(" ".join("p%dk_u%d=runs/bc6_ch8_drop_cap/checkpoint_%06d.pt" % (k // 1000, u, u) for k, u in picks))
PY
)
echo "############ drop_cap within-run ladder: $CK"
# only the NEWEST checkpoint plays: the pairs among the older ones are
# deterministic replays of the previous ladder job
NEW=$(printf '%s' "$CK" | awk '{print $NF}' | cut -d= -f1)
$V scripts/roundrobin.py --config configs/bc6_ch8.yaml --games 4096 --ckpts $CK --anchor $NEW
echo "LADDER DONE"

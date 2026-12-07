#!/bin/sh
# Within-run ladder for the 11M: last PROMOTED checkpoint at or before each
# thousand from u2000, round-robin at 4096 games. Promotion updates come
# from the eval lines of each job log (evals every 50 from its resume point).
#SBATCH -A your-account
#SBATCH -p hopper
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH -t 04:00:00
#SBATCH --output=cluster/ladder_m11_%j.out
cd /path/to/work/kaggle-farm
export PYTHONUNBUFFERED=1
V=/path/to/work/envs/venv-bw/bin/python
CK=$($V - <<'PY'
import os
jobs = [("cluster/bc10m_ch8_1808791.out", 0), ("cluster/bc10m_ch8_1809068.out", 1050),
        ("cluster/bc10m_ch8_1809070.out", 1050), ("cluster/bc10m_ch8_1809072.out", 1050),
        ("cluster/bc10m_ch8_1809077.out", 2000), ("cluster/bc10m_ch8_1809200.out", 3450)]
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
for k in list(range(2000, max(ups) + 1, 1000)) + [max(ups)]:
    c = [u for u in ups if u <= k and os.path.exists("runs/bc10m_ch8/checkpoint_%06d.pt" % u)]
    if c and c[-1] not in [p for _, p in picks]:
        picks.append((k, c[-1]))
print(" ".join("u%d=runs/bc10m_ch8/checkpoint_%06d.pt" % (u, u) for _, u in picks))
PY
)
echo "############ 11M within-run ladder: $CK"
$V scripts/roundrobin.py --config configs/bc10m_ch8.yaml --games 4096 --ckpts $CK
echo "LADDER M11 DONE"

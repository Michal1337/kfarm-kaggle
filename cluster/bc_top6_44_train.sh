#!/bin/sh
# 2M clone (bc6_ch8 net) on the public-dump games where BOTH seats are current
# top-6 teams (DSM, Unknown Mother-Goose, DECEM, M & M & P & Q, Boey, Vadim
# Vasilenko) and BOTH end on 4 quads (09-23: 38, 09-24: 127). Both seats are
# cloned; best validation epoch kept.
#   sbatch --dependency=afterok:<09-24 build> cluster/bc_top6_44_train.sh
#SBATCH -A your-account
#SBATCH -p hopper-2
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH -t 12:00:00
#SBATCH --output=cluster/bc_top6_44_train_%j.out
cd /path/to/work/kaggle-farm
export PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8
VE=/path/to/work/envs/venv-bw
EV=/path/to/work/envs/venv-eval
date
OMP_NUM_THREADS=1 $EV/bin/python scripts/top6_pairs.py cluster/replay/top6_teams.json \
    bc/ladder/2026-09-18 bc/ladder/2026-09-19 bc/ladder/2026-09-20 bc/ladder/2026-09-21 \
    bc/ladder/2026-09-22 bc/ladder/2026-09-23 bc/ladder/2026-09-24 \
    --ids-out cluster/replay/top6_pairs_ids.json
SD=bc/shards_top6_44
mkdir -p $SD
$EV/bin/python - <<'EOF'
import json, os
ids = json.load(open("cluster/replay/top6_pairs_ids.json"))["4-4"]
sd = "bc/shards_top6_44"
have = miss = 0
for i in ids:
    src = os.path.abspath("bc/shards8/%d.pt" % i)
    dst = os.path.join(sd, "%d.pt" % i)
    if not os.path.exists(src):
        miss += 1
        continue
    if not os.path.lexists(dst):
        os.symlink(src, dst)
    have += 1
print("4-4 top-6 games: %d, shards linked %d, missing %d" % (len(ids), have, miss))
EOF
$VE/bin/python scripts/bc_train2.py --shards $SD --model-config configs/bc6_ch8.yaml \
    --out runs/bc_top6_44_clone.pt --min-quads 4 --select money --clone-money 0 \
    --val-mode episode --epochs 12 --batch 512
echo 'BC TOP6 44 TRAIN DONE'; date

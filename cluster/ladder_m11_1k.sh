#!/bin/sh
# 11M within-run ladder, every 1k updates: the checkpoint given first plays
# each older one given after it, 4096 games per pair, deterministic (argmax),
# seats alternating. One job per new checkpoint so the pairs fan out.
#   sbatch cluster/ladder_m11_1k.sh 11000 6000 7000 8000 9000 10000
#SBATCH -A your-account
#SBATCH -p hopper
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH -t 03:00:00
#SBATCH --output=cluster/ladder_m11_1k_%j.out
cd /path/to/work/kaggle-farm
export PYTHONUNBUFFERED=1
V=/path/to/work/envs/venv-bw/bin/python
NEW=$1; shift
CK="u$NEW=runs/bc10m_ch8/checkpoint_$(printf %06d $NEW).pt"
for u in "$@"; do CK="$CK u$u=runs/bc10m_ch8/checkpoint_$(printf %06d $u).pt"; done
echo "############ 11M ladder (every 1k): u$NEW vs $*"
$V scripts/roundrobin.py --config configs/bc10m_ch8.yaml --games 4096 --ckpts $CK --anchor u$NEW
echo "LADDER M11 1K DONE"

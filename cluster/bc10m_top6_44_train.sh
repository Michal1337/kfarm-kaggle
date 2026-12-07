#!/bin/sh
# 10M clone (bc10m_ch8 net: d320/8h/L8, 11.0M params) on bc/shards_top6_44: the
# public-dump games where BOTH seats are current top-6 teams and BOTH end on 4
# quads (165 games, 09-23/24). Both seats cloned; best validation epoch kept.
# 20 epochs: the 2M clone on the same data was still improving at epoch 11.
#SBATCH -A your-account
#SBATCH -p short
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
#SBATCH -t 12:00:00
#SBATCH --output=cluster/bc10m_top6_44_train_%j.out
cd /path/to/work/kaggle-farm
export PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8
VE=/path/to/work/envs/venv-bw
date
$VE/bin/python scripts/bc_train2.py --shards bc/shards_top6_44 --model-config configs/bc10m_ch8.yaml \
    --out runs/bc10m_top6_44_clone.pt --min-quads 4 --select money --clone-money 0 \
    --val-mode episode --epochs 20 --batch 512
echo 'BC10M TOP6 44 TRAIN DONE'; date

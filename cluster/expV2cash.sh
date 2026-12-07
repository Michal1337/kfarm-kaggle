#!/bin/sh
# expV2cash: terminal-reward-only v2 (see configs/expV2cash.yaml). 2x H100
# DDP (pattern proven on stud-3), .venv torch 2.5.1 (full compile + graphs
# proven; mix_grid2/mix_points pinned eager). Self-resuming.
#SBATCH -A your-account
#SBATCH -p hopper
#SBATCH --gres=gpu:h100:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH -t 24:00:00
#SBATCH --output=cluster/expV2cash_%j.out
cd /path/to/work/kaggle-farm
CKPT=runs/expV2cash/checkpoint_latest.pt
export PYTHONUNBUFFERED=1 MASTER_ADDR=127.0.0.1 MASTER_PORT=29691 WORLD_SIZE=2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
VENV=.venv
if [ -f "$CKPT" ]; then RES="--resume $CKPT"; else RES=""; fi
RANK=0 LOCAL_RANK=0 $VENV/bin/python -u scripts/train_ppo.py \
    --config configs/expV2cash.yaml $RES &
RANK=1 LOCAL_RANK=1 $VENV/bin/python -u scripts/train_ppo.py \
    --config configs/expV2cash.yaml $RES &
wait

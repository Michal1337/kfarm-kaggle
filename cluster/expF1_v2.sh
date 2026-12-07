#!/bin/sh
# F1 recipe from scratch, corrected phi, lr 1e-4. H100s (80GB): this recipe
# keeps the teacher on, and the teacher's extra forward inside collect is what
# OOMed the 40GB A100s at first promotion. Doubles as its own resume leg.
#SBATCH -A your-account
#SBATCH -p hopper
#SBATCH --gres=gpu:h100:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH -t 24:00:00
#SBATCH --output=cluster/expF1_v2_%j.out
cd /path/to/work/kaggle-farm
CKPT=runs/expF1_v2/checkpoint_latest.pt
export PYTHONUNBUFFERED=1 MASTER_ADDR=127.0.0.1 MASTER_PORT=29643 WORLD_SIZE=2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
VENV=.venv
if [ -f "$CKPT" ]; then RES="--resume $CKPT"; else RES=""; fi
RANK=0 LOCAL_RANK=0 $VENV/bin/python -u scripts/train_ppo.py \
    --config configs/expF1_v2.yaml $RES &
RANK=1 LOCAL_RANK=1 $VENV/bin/python -u scripts/train_ppo.py \
    --config configs/expF1_v2.yaml $RES &
wait

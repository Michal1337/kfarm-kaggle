#!/bin/sh
# REF recipe from scratch, corrected phi, lr 1e-4. A100s are fine: this
# config has the teacher OFF, which is what made the 40GB cards viable.
#SBATCH -A your-account
#SBATCH -p short
#SBATCH --gres=gpu:a100:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH -t 24:00:00
#SBATCH --output=cluster/expREF_v2_%j.out
cd /path/to/work/kaggle-farm
CKPT=runs/expREF_v2/checkpoint_latest.pt
export PYTHONUNBUFFERED=1 MASTER_ADDR=127.0.0.1 MASTER_PORT=29647 WORLD_SIZE=2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
VENV=.venv
if [ -f "$CKPT" ]; then RES="--resume $CKPT"; else RES=""; fi
RANK=0 LOCAL_RANK=0 $VENV/bin/python -u scripts/train_ppo.py \
    --config configs/expREF_v2.yaml $RES &
RANK=1 LOCAL_RANK=1 $VENV/bin/python -u scripts/train_ppo.py \
    --config configs/expREF_v2.yaml $RES &
wait

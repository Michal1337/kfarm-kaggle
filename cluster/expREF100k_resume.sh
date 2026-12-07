#!/bin/sh
#SBATCH -A your-account
#SBATCH -p short
#SBATCH --gres=gpu:a100:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH -t 24:00:00
#SBATCH --output=cluster/expREF100k_resume_%j.out
cd /path/to/work/kaggle-farm
CKPT=runs/expREF100k/checkpoint_latest.pt
if [ ! -f "$CKPT" ]; then echo "no checkpoint at $CKPT, nothing to resume"; exit 0; fi
export PYTHONUNBUFFERED=1 MASTER_ADDR=127.0.0.1 MASTER_PORT=29611 WORLD_SIZE=2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
VENV=.venv
RANK=0 LOCAL_RANK=0 $VENV/bin/python -u scripts/train_ppo.py \
    --config configs/expREF100k.yaml --resume $CKPT &
RANK=1 LOCAL_RANK=1 $VENV/bin/python -u scripts/train_ppo.py \
    --config configs/expREF100k.yaml --resume $CKPT &
wait

#!/bin/sh
# stud-3 = short-temporary Blackwell rtx6000 -> venv-bw, NOT .venv.
# Head job doubles as the resume leg: picks up the checkpoint if one exists.
#SBATCH -A your-account
#SBATCH -p short-temporary
#SBATCH --gres=gpu:rtx6000:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH -t 03:00:00
#SBATCH --output=cluster/expF1_own_%j.out
cd /path/to/work/kaggle-farm
CKPT=runs/expF1_own/checkpoint_latest.pt
export PYTHONUNBUFFERED=1 MASTER_ADDR=127.0.0.1 MASTER_PORT=29627 WORLD_SIZE=2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
VENV=/path/to/work/envs/venv-bw
if [ -f "$CKPT" ]; then RES="--resume $CKPT"; else RES=""; fi
RANK=0 LOCAL_RANK=0 $VENV/bin/python -u scripts/train_ppo.py \
    --config configs/expF1_own.yaml $RES &
RANK=1 LOCAL_RANK=1 $VENV/bin/python -u scripts/train_ppo.py \
    --config configs/expF1_own.yaml $RES &
wait

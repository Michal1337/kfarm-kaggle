#!/bin/sh
# expV2streambc_h64: terminal +-1 only, bare, BC-kickstart from the 10-epoch
# ladder clone (see configs/expV2streambc_h64.yaml). stud-3 Blackwells -> 
# venv-bw, NOT .venv. Self-resuming.
#SBATCH -A your-account
#SBATCH -p short-temporary
#SBATCH --gres=gpu:rtx6000:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH -t 24:00:00
#SBATCH --output=cluster/expV2streambc_h64_%j.out
cd /path/to/work/kaggle-farm
CKPT=runs/expV2streambc_h64/checkpoint_latest.pt
export PYTHONUNBUFFERED=1 MASTER_ADDR=127.0.0.1 MASTER_PORT=29700 WORLD_SIZE=2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
VENV=/path/to/work/envs/venv-bw
if [ -f "$CKPT" ]; then RES="--resume $CKPT"; else RES=""; fi
RANK=0 LOCAL_RANK=0 $VENV/bin/python -u scripts/train_ppo.py \
    --config configs/expV2streambc_h64.yaml $RES &
RANK=1 LOCAL_RANK=1 $VENV/bin/python -u scripts/train_ppo.py \
    --config configs/expV2streambc_h64.yaml $RES &
wait

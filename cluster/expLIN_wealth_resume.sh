#!/bin/sh
#SBATCH -A your-account
#SBATCH -p hopper-2
#SBATCH --gres=gpu:h200_4g.71gb:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH -t 24:00:00
#SBATCH --output=cluster/expLIN_wealth_resume_%j.out
cd /path/to/work/kaggle-farm
CKPT=runs/expLIN_wealth/checkpoint_latest.pt
if [ ! -f "$CKPT" ]; then echo "no checkpoint at $CKPT, nothing to resume"; exit 0; fi
export PYTHONUNBUFFERED=1 MASTER_ADDR=127.0.0.1 MASTER_PORT=29575 WORLD_SIZE=2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export NCCL_IB_DISABLE=1 NCCL_P2P_DISABLE=1
VENV=.venv
RANK=0 LOCAL_RANK=0 $VENV/bin/python -u scripts/train_ppo.py \
    --config configs/expLIN_wealth.yaml --resume $CKPT &
RANK=1 LOCAL_RANK=1 $VENV/bin/python -u scripts/train_ppo.py \
    --config configs/expLIN_wealth.yaml --resume $CKPT &
wait

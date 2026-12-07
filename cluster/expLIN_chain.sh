#!/bin/sh
#SBATCH -A your-account
#SBATCH -p hopper-2
#SBATCH --gres=gpu:h200_4g.71gb:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
# Short leg (not 24h) so the job BACKFILLS into the gap before hopper-2's
# planned reservation instead of waiting for it; the resume chain continues.
#SBATCH -t 03:00:00
#SBATCH --output=cluster/expLIN_chain_%j.out
cd /path/to/work/kaggle-farm
export PYTHONUNBUFFERED=1 MASTER_ADDR=127.0.0.1 MASTER_PORT=29583 WORLD_SIZE=2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export NCCL_IB_DISABLE=1 NCCL_P2P_DISABLE=1
VENV=.venv
RANK=0 LOCAL_RANK=0 $VENV/bin/python -u scripts/train_ppo.py \
    --config configs/expLIN_chain.yaml &
RANK=1 LOCAL_RANK=1 $VENV/bin/python -u scripts/train_ppo.py \
    --config configs/expLIN_chain.yaml &
wait

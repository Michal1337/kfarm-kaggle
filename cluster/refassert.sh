#!/bin/sh
# expV2ref on 2x h200 3g MIG slices, DDP (v3lr3 pattern) — moved from the
# single-slice config for throughput; run config unchanged. Self-resuming.
#SBATCH -A your-account
#SBATCH -p hopper-2
#SBATCH --gres=gpu:h200_3g.71gb:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --output=cluster/refassert_%j.out
#SBATCH -t 04:00:00
cd /path/to/work/kaggle-farm
CKPT=runs/expV2ref/checkpoint_latest.pt
export PYTHONUNBUFFERED=1 CUDA_LAUNCH_BLOCKING=1 MASTER_ADDR=127.0.0.1 MASTER_PORT=29673 WORLD_SIZE=2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export NCCL_IB_DISABLE=1 NCCL_P2P_DISABLE=1
VENV=.venv
if [ -f "$CKPT" ]; then RES="--resume $CKPT"; else RES=""; fi
RANK=0 LOCAL_RANK=0 $VENV/bin/python -u scripts/train_ppo.py \
    --config configs/expV2ref.yaml $RES &
RANK=1 LOCAL_RANK=1 $VENV/bin/python -u scripts/train_ppo.py \
    --config configs/expV2ref.yaml $RES &
wait

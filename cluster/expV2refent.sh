#!/bin/sh
# expV2refent on 2x A100-40GB (dgx) -- fixed v2-native init + mixture_k 4 + grid-5
# stem-key pointer + collect graphs (see configs/expV2refent.yaml). dgx A100s (.venv).
# 40GB fits: SAMPLED amount stats shrink the teacher pass ~25x vs the
# exact-grid teachers that OOMed these nodes in the old-arch era. First v2 run under
# DDP; the zero-grad head anchor keeps find_unused_parameters=False safe.
# Self-resuming.
#SBATCH -A your-account
#SBATCH -p short
#SBATCH --gres=gpu:a100:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH -t 24:00:00
#SBATCH --output=cluster/expV2refent_%j.out
cd /path/to/work/kaggle-farm
CKPT=runs/expV2refent/checkpoint_latest.pt
export PYTHONUNBUFFERED=1 MASTER_ADDR=127.0.0.1 MASTER_PORT=29683 WORLD_SIZE=2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
VENV=.venv
if [ -f "$CKPT" ]; then RES="--resume $CKPT"; else RES=""; fi
RANK=0 LOCAL_RANK=0 $VENV/bin/python -u scripts/train_ppo.py \
    --config configs/expV2refent.yaml $RES &
RANK=1 LOCAL_RANK=1 $VENV/bin/python -u scripts/train_ppo.py \
    --config configs/expV2refent.yaml $RES &
wait

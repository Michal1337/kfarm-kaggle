#!/bin/sh
# expV2ref: main v2 line -- fixed v2-native init + mixture_k 4 + grid-5
# stem-key pointer + collect graphs (see configs/expV2ref.yaml). stud-3
# (Blackwell rtx6000 96GB x2) -> venv-bw, NOT .venv. First v2 run under
# DDP; the zero-grad head anchor keeps find_unused_parameters=False safe.
# Self-resuming.
#SBATCH -A your-account
#SBATCH -p short-temporary
#SBATCH --gres=gpu:rtx6000:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH -t 24:00:00
#SBATCH --output=cluster/expV2ref_%j.out
cd /path/to/work/kaggle-farm
CKPT=runs/expV2ref/checkpoint_latest.pt
export PYTHONUNBUFFERED=1 MASTER_ADDR=127.0.0.1 MASTER_PORT=29685 WORLD_SIZE=2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
VENV=/path/to/work/envs/venv-bw
if [ -f "$CKPT" ]; then RES="--resume $CKPT"; else RES=""; fi
RANK=0 LOCAL_RANK=0 $VENV/bin/python -u scripts/train_ppo.py \
    --config configs/expV2ref.yaml $RES &
RANK=1 LOCAL_RANK=1 $VENV/bin/python -u scripts/train_ppo.py \
    --config configs/expV2ref.yaml $RES &
wait

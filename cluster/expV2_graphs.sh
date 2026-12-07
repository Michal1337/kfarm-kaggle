#!/bin/sh
# v2 collect_graphs=true A/B arm (see configs/expV2_graphs.yaml). Single
# h200 3g MIG slice, single process -- v2 under DDP is untested and this arm
# must isolate ONE variable (CUDA-graphed ladder sampling). Self-resuming.
#SBATCH -A your-account
#SBATCH -p hopper-2
#SBATCH --gres=gpu:h200_3g.71gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH -t 24:00:00
#SBATCH --output=cluster/expV2_graphs_%j.out
cd /path/to/work/kaggle-farm
CKPT=runs/expV2_graphs/checkpoint_latest.pt
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
VENV=.venv
if [ -f "$CKPT" ]; then RES="--resume $CKPT"; else RES=""; fi
$VENV/bin/python -u scripts/train_ppo.py \
    --config configs/expV2_graphs.yaml $RES

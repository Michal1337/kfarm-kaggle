#!/bin/sh
# v2 architecture pilot (net2/spec2 OWL-ladder, docs/REBUILD.md). Single
# H100: first run of the new stack -- read sps at grid 10 / T=273 and
# validate the ladder trains before any DDP/scale decisions. Self-resuming.
#SBATCH -A your-account
#SBATCH -p hopper
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH -t 24:00:00
#SBATCH --output=cluster/expV2_pilot_%j.out
cd /path/to/work/kaggle-farm
CKPT=runs/expV2_pilot/checkpoint_latest.pt
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
VENV=.venv
if [ -f "$CKPT" ]; then RES="--resume $CKPT"; else RES=""; fi
$VENV/bin/python -u scripts/train_ppo.py \
    --config configs/expV2_pilot.yaml $RES

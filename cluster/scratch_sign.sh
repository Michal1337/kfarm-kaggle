#!/bin/sh
# scratch_sign: scratch_fixed + terminal sign 1.0 (see
# configs/scratch_sign.yaml). stud-3 rtx6000:2, venv-bw. Self-resuming.
#SBATCH -A your-account
#SBATCH -p short-temporary
#SBATCH -w stud-3
#SBATCH --gres=gpu:rtx6000:2
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH -t 24:00:00
#SBATCH --output=cluster/scratch_sign_%j.out
cd /path/to/work/kaggle-farm
CKPT=runs/scratch_sign/checkpoint_latest.pt
export PYTHONUNBUFFERED=1 MASTER_ADDR=127.0.0.1 MASTER_PORT=29772 WORLD_SIZE=2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
VENV=/path/to/work/envs/venv-bw
if [ -f "$CKPT" ]; then RES="--resume $CKPT"; else RES=""; fi
RANK=0 LOCAL_RANK=0 $VENV/bin/python -u scripts/train_ppo.py     --config configs/scratch_sign.yaml $RES &
RANK=1 LOCAL_RANK=1 $VENV/bin/python -u scripts/train_ppo.py     --config configs/scratch_sign.yaml $RES &
wait

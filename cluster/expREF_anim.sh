#!/bin/sh
# expREF100k's config, FROM SCRATCH, with the animal ramp on from update 1.
# dgx A100s are fine here: this config has the teacher OFF (teacher_kl_coef 0),
# and it was the teacher's extra forward inside collect_rollout that OOMed the
# 40GB cards at first promotion. Doubles as its own resume leg.
#SBATCH -A your-account
#SBATCH -p short
#SBATCH --gres=gpu:a100:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH -t 24:00:00
#SBATCH --output=cluster/expREF_anim_%j.out
cd /path/to/work/kaggle-farm
CKPT=runs/expREF_anim/checkpoint_latest.pt
export PYTHONUNBUFFERED=1 MASTER_ADDR=127.0.0.1 MASTER_PORT=29639 WORLD_SIZE=2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
VENV=.venv
if [ -f "$CKPT" ]; then RES="--resume $CKPT"; else RES=""; fi
RANK=0 LOCAL_RANK=0 $VENV/bin/python -u scripts/train_ppo.py \
    --config configs/expREF_anim.yaml $RES &
RANK=1 LOCAL_RANK=1 $VENV/bin/python -u scripts/train_ppo.py \
    --config configs/expREF_anim.yaml $RES &
wait

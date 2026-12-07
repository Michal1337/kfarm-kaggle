#!/bin/sh
# From-scratch animal-ramp arm. hopper-2 3g MIG (71GB), NOT the dgx A100s:
# this recipe keeps the teacher on (teacher_kl_coef 1e-3) and the teacher's
# extra forward inside collect_rollout is exactly what OOMed the 40GB A100s
# at the first promotion (jobs 1752344 and 1752320). expF1_lin ran this same
# size on a 3g slice with the teacher on and promoted without trouble.
# Doubles as its own resume leg. 24h legs: both partitions cap at 24h.
#SBATCH -A your-account
#SBATCH -p hopper-2
#SBATCH --gres=gpu:h200_3g.71gb:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH -t 24:00:00
#SBATCH --output=cluster/expF1_v3lr3_%j.out
cd /path/to/work/kaggle-farm
CKPT=runs/expF1_v3lr3/checkpoint_latest.pt
export PYTHONUNBUFFERED=1 MASTER_ADDR=127.0.0.1 MASTER_PORT=29659 WORLD_SIZE=2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export NCCL_IB_DISABLE=1 NCCL_P2P_DISABLE=1
VENV=.venv
if [ -f "$CKPT" ]; then RES="--resume $CKPT"; else RES=""; fi
RANK=0 LOCAL_RANK=0 $VENV/bin/python -u scripts/train_ppo.py \
    --config configs/expF1_v3lr3.yaml $RES &
RANK=1 LOCAL_RANK=1 $VENV/bin/python -u scripts/train_ppo.py \
    --config configs/expF1_v3lr3.yaml $RES &
wait

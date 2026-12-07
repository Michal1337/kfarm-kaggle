#!/bin/sh
# prodphi_d0to11_lam1_h256_v3obs: the production phi, 70% of episodes started from a REAL
# top-of-ladder position (days 7-12) with an HONEST clock -- a day-7 farm gets
# the 23 days it really had, not a fresh 30. Same recipe as prodphi_bc
# otherwise, so that run is the control for the start distribution.
# Self-resuming.
#SBATCH -A your-account
#SBATCH -p hopper
#SBATCH --gres=gpu:h100:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH -t 24:00:00
#SBATCH --output=cluster/prodphi_d0to11_lam1_h256_v3obs_%j.out
cd /path/to/work/kaggle-farm
CKPT=runs/prodphi_d0to11_lam1_h256_v3obs/checkpoint_latest.pt
export PYTHONUNBUFFERED=1 MASTER_ADDR=127.0.0.1 MASTER_PORT=29754 WORLD_SIZE=2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
VENV=/path/to/work/envs/venv-bw
# first launch: start from the BC ladder clone (copied in as the
# run's checkpoint_latest.pt before sbatch, resumed at update 0)
if [ -f "$CKPT" ]; then RES="--resume $CKPT"; else RES=""; fi
RANK=0 LOCAL_RANK=0 $VENV/bin/python -u scripts/train_ppo.py     --config configs/prodphi_d0to11_lam1_h256_v3obs.yaml $RES &
RANK=1 LOCAL_RANK=1 $VENV/bin/python -u scripts/train_ppo.py     --config configs/prodphi_d0to11_lam1_h256_v3obs.yaml $RES &
wait

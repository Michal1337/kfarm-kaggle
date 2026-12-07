#!/bin/sh
# scratch_own_land: the production phi, 70% of episodes started from a REAL
# top-of-ladder position (days 7-12) with an HONEST clock -- a day-7 farm gets
# the 23 days it really had, not a fresh 30. Same recipe as prodphi_bc
# otherwise, so that run is the control for the start distribution.
# Self-resuming.
#SBATCH -A your-account
#SBATCH -p hopper-2
#SBATCH --gres=gpu:h200_4g.71gb:2
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH -t 24:00:00
#SBATCH --output=cluster/scratch_own_land_%j.out
cd /path/to/work/kaggle-farm
CKPT=runs/scratch_own_land/checkpoint_latest.pt
export PYTHONUNBUFFERED=1 MASTER_ADDR=127.0.0.1 MASTER_PORT=29769 WORLD_SIZE=2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# hopper-2 ONLY: NCCL dies in init without these
export NCCL_IB_DISABLE=1 NCCL_P2P_DISABLE=1
VENV=/path/to/work/envs/venv-bw
# first launch: start from the BC ladder clone (copied in as the
# run's checkpoint_latest.pt before sbatch, resumed at update 0)
if [ -f "$CKPT" ]; then RES="--resume $CKPT"; else RES=""; fi
RANK=0 LOCAL_RANK=0 $VENV/bin/python -u scripts/train_ppo.py     --config configs/scratch_own_land.yaml $RES &
RANK=1 LOCAL_RANK=1 $VENV/bin/python -u scripts/train_ppo.py     --config configs/scratch_own_land.yaml $RES &
wait

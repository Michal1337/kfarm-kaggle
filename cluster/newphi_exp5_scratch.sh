#!/bin/sh
# newphi_exp5_scratch: CONVEX melt (exp 0.5), fresh init, ent 1e-3 anti-weld floor. Self-resuming.
#SBATCH -A your-account
#SBATCH -p hopper-2
# dgx a100 is held by a reservation; hopper-2's 3g MIG slices are free
#SBATCH --gres=gpu:h200_3g.71gb:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH -t 24:00:00
#SBATCH --output=cluster/newphi_exp5_scratch_%j.out
cd /path/to/work/kaggle-farm
CKPT=runs/newphi_exp5_scratch/checkpoint_latest.pt
export PYTHONUNBUFFERED=1 MASTER_ADDR=127.0.0.1 MASTER_PORT=29734 WORLD_SIZE=2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# hopper-2 ONLY: NCCL dies in init without these
export NCCL_IB_DISABLE=1 NCCL_P2P_DISABLE=1
VENV=/path/to/work/envs/venv-bw
if [ -f "$CKPT" ]; then RES="--resume $CKPT"; else RES=""; fi
RANK=0 LOCAL_RANK=0 $VENV/bin/python -u scripts/train_ppo.py     --config configs/newphi_exp5_scratch.yaml $RES &
RANK=1 LOCAL_RANK=1 $VENV/bin/python -u scripts/train_ppo.py     --config configs/newphi_exp5_scratch.yaml $RES &
wait

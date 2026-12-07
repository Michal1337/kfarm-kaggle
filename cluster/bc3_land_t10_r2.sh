#!/bin/sh
# bc3_land_t10_r2: D's reward, A's layout, from runs/bc3_clone_3d.pt (copied
# in as checkpoint_latest.pt before sbatch, resumed at update 0).
# hopper-2, TWO h200_3g.71gb MIG slices, two ranks x 8192 envs. Self-resuming.
#SBATCH -A your-account
#SBATCH -p hopper-2
#SBATCH --gres=gpu:h200_3g.71gb:2
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
#SBATCH -t 24:00:00
#SBATCH --output=cluster/bc3_land_t10_r2_%j.out
cd /path/to/work/kaggle-farm
CKPT=runs/bc3_land_t10_r2/checkpoint_latest.pt
export PYTHONUNBUFFERED=1 MASTER_ADDR=127.0.0.1 MASTER_PORT=29780 WORLD_SIZE=2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export NCCL_IB_DISABLE=1 NCCL_P2P_DISABLE=1
VENV=/path/to/work/envs/venv-bw
if [ -f "$CKPT" ]; then RES="--resume $CKPT"; else RES=""; fi
RANK=0 LOCAL_RANK=0 $VENV/bin/python -u scripts/train_ppo.py --config configs/bc3_land_t10_r2.yaml $RES &
RANK=1 LOCAL_RANK=1 $VENV/bin/python -u scripts/train_ppo.py --config configs/bc3_land_t10_r2.yaml $RES &
wait

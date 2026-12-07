#!/bin/sh
# expV2anchorlo: stream reward, bare, BC-kickstart from the 10-epoch
# ladder clone (see configs/expV2anchorlo.yaml). 2x H100, .venv.
# Self-resuming.
#SBATCH -A your-account
#SBATCH -p hopper-2
#SBATCH --gres=gpu:h200:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH -t 24:00:00
#SBATCH --output=cluster/expV2anchorlo_%j.out
cd /path/to/work/kaggle-farm
CKPT=runs/expV2anchorlo/checkpoint_latest.pt
export PYTHONUNBUFFERED=1 MASTER_ADDR=127.0.0.1 MASTER_PORT=29707 WORLD_SIZE=2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# hopper-2 ONLY: NCCL dies in init without these
export NCCL_IB_DISABLE=1 NCCL_P2P_DISABLE=1
VENV=/path/to/work/envs/venv-bw
if [ -f "$CKPT" ]; then RES="--resume $CKPT"; else RES=""; fi
RANK=0 LOCAL_RANK=0 $VENV/bin/python -u scripts/train_ppo.py \
    --config configs/expV2anchorlo.yaml $RES &
RANK=1 LOCAL_RANK=1 $VENV/bin/python -u scripts/train_ppo.py \
    --config configs/expV2anchorlo.yaml $RES &
wait

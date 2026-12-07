#!/bin/sh
# bc3_noland_tile09: value_land off + tile discount 0.9, otherwise the bc3_prodphi
# recipe, from runs/bc3_clone_3d.pt (copied in as the run's
# checkpoint_latest.pt before sbatch, resumed at update 0).
# hopper-2, FOUR h200_4g.71gb MIG slices, venv-bw. Self-resuming.
#SBATCH -A your-account
#SBATCH -p hopper-2
#SBATCH --gres=gpu:h200_4g.71gb:4
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH -t 24:00:00
#SBATCH --output=cluster/bc3_noland_tile09_%j.out
cd /path/to/work/kaggle-farm
CKPT=runs/bc3_noland_tile09/checkpoint_latest.pt
export PYTHONUNBUFFERED=1 MASTER_ADDR=127.0.0.1 MASTER_PORT=29775 WORLD_SIZE=4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# hopper-2 ONLY: NCCL dies in init without these
export NCCL_IB_DISABLE=1 NCCL_P2P_DISABLE=1
VENV=/path/to/work/envs/venv-bw
if [ -f "$CKPT" ]; then RES="--resume $CKPT"; else RES=""; fi
for R in 0 1 2 3; do
    RANK=$R LOCAL_RANK=$R $VENV/bin/python -u scripts/train_ppo.py --config configs/bc3_noland_tile09.yaml $RES &
done
wait

#!/bin/sh
# bc3_land_t10_log: D's recipe with the log potential, from
# runs/bc3_clone_3d.pt (copied in as checkpoint_latest.pt before sbatch).
# stud-3 rtx6000:2, TWO ranks x 8192 envs. Self-resuming.
#SBATCH -A your-account
#SBATCH -p short-temporary
#SBATCH -w stud-3
#SBATCH --gres=gpu:rtx6000:2
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH -t 24:00:00
#SBATCH --output=cluster/bc3_land_t10_log_%j.out
cd /path/to/work/kaggle-farm
CKPT=runs/bc3_land_t10_log/checkpoint_latest.pt
export PYTHONUNBUFFERED=1 MASTER_ADDR=127.0.0.1 MASTER_PORT=29778 WORLD_SIZE=2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
VENV=/path/to/work/envs/venv-bw
if [ -f "$CKPT" ]; then RES="--resume $CKPT"; else RES=""; fi
RANK=0 LOCAL_RANK=0 $VENV/bin/python -u scripts/train_ppo.py --config configs/bc3_land_t10_log.yaml $RES &
RANK=1 LOCAL_RANK=1 $VENV/bin/python -u scripts/train_ppo.py --config configs/bc3_land_t10_log.yaml $RES &
wait

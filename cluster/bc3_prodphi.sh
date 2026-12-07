#!/bin/sh
# bc3_prodphi: PPO fine-tune from runs/bc3_clone_3d.pt (copied in as the
# run's checkpoint_latest.pt before sbatch, resumed at update 0). stud-3
# rtx6000:2, venv-bw. Self-resuming.
#SBATCH -A your-account
#SBATCH -p short-temporary
#SBATCH -w stud-3
#SBATCH --gres=gpu:rtx6000:2
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH -t 24:00:00
#SBATCH --output=cluster/bc3_prodphi_%j.out
cd /path/to/work/kaggle-farm
CKPT=runs/bc3_prodphi/checkpoint_latest.pt
export PYTHONUNBUFFERED=1 MASTER_ADDR=127.0.0.1 MASTER_PORT=29773 WORLD_SIZE=2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
VENV=/path/to/work/envs/venv-bw
if [ -f "$CKPT" ]; then RES="--resume $CKPT"; else RES=""; fi
RANK=0 LOCAL_RANK=0 $VENV/bin/python -u scripts/train_ppo.py --config configs/bc3_prodphi.yaml $RES &
RANK=1 LOCAL_RANK=1 $VENV/bin/python -u scripts/train_ppo.py --config configs/bc3_prodphi.yaml $RES &
wait

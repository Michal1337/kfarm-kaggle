#!/bin/sh
# Animal chain audit of the 1x floor run's latest checkpoint, training conditions.
#SBATCH -A your-account
#SBATCH -p hopper
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH -t 01:00:00
#SBATCH --output=cluster/animal_chain_audit_%j.out
cd /path/to/work/kaggle-farm
export PYTHONUNBUFFERED=1
cp runs/phimax_scratch_floor/checkpoint_latest.pt /tmp/floor_audit_ckpt.pt
/path/to/work/envs/venv-bw/bin/python scripts/animal_chain_audit.py --config configs/phimax_scratch_floor.yaml --ckpt /tmp/floor_audit_ckpt.pt --games 1024

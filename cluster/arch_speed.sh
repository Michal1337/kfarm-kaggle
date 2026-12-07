#!/bin/sh
#SBATCH -A your-account
#SBATCH -p hopper
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH -t 00:40:00
#SBATCH --output=cluster/arch_speed_%j.out
cd /path/to/work/kaggle-farm
export PYTHONUNBUFFERED=1
nvidia-smi --query-gpu=name --format=csv,noheader
/path/to/work/envs/venv-bw/bin/python scripts/arch_speed.py \
    --config configs/bc5_main.yaml --envs 4096 --iters 20
echo "ARCH SPEED DONE"

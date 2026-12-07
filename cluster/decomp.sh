#!/bin/sh
# Sale decomposition of one pair. Args: TAG A=path B=path
#SBATCH -A your-account
#SBATCH -p hopper
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH -t 02:00:00
#SBATCH --output=cluster/decomp_%j.out
cd /path/to/work/kaggle-farm
export PYTHONUNBUFFERED=1
TAG=$1; shift
echo "############ $TAG"
/path/to/work/envs/venv-bw/bin/python scripts/sell_decompose.py --config configs/bc6_ch8.yaml --games 1024 --a "$1" --b "$2"

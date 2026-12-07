#!/bin/sh
# The four ~10M candidates (flat heads, 8 heads, mlp 2.0) against the live
# d160 arm, on one H100 at the production per-rank batch. head_dim is a
# multiple of 8 for every row, so the fused attention path is in play for all.
#SBATCH -A your-account
#SBATCH -p hopper
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH -t 00:40:00
#SBATCH --output=cluster/arch_speed3_%j.out
cd /path/to/work/kaggle-farm
export PYTHONUNBUFFERED=1
nvidia-smi --query-gpu=name --format=csv,noheader
/path/to/work/envs/venv-bw/bin/python scripts/arch_speed.py \
    --config configs/bc6_noch8.yaml --envs 4096 --iters 20 \
    --arms 160:4:2.0:0:4,320:8:2.0:0:6,320:8:2.0:0:8,384:8:2.0:0:4,256:8:2.0:0:12
echo "ARCH SPEED 3 DONE"

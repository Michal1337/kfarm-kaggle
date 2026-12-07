#!/bin/sh
# Second pass: the widths under consideration, all with head_dim a multiple
# of 8 so none of them sits on the slow attention fallback that cost the live
# flat arm 2.3x (d152 with 8 heads -> head_dim 19).
#SBATCH -A your-account
#SBATCH -p hopper
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH -t 00:40:00
#SBATCH --output=cluster/arch_speed2_%j.out
cd /path/to/work/kaggle-farm
export PYTHONUNBUFFERED=1
nvidia-smi --query-gpu=name --format=csv,noheader
/path/to/work/envs/venv-bw/bin/python scripts/arch_speed.py \
    --config configs/bc5_main.yaml --envs 4096 --iters 20 \
    --arms 128:8:4.0:1,152:8:2.0:0,128:4:2.0:0,160:4:2.0:0,192:4:2.0:0
echo "ARCH SPEED 2 DONE"

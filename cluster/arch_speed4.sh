#!/bin/sh
# 20M and 50M candidates against the 2M and 11M nets, on one rtx6000. Turing
# has no bf16 tensor cores, so the ABSOLUTE numbers do not transfer to the
# H200s; the ratios between shapes (depth vs width) are what this is for.
# Half the production per-rank batch (2048 envs) to fit 24 GB at 50M.
#SBATCH -A your-account
#SBATCH -p short-temporary
#SBATCH -w stud-3
#SBATCH --gres=gpu:rtx6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH -t 01:30:00
#SBATCH --output=cluster/arch_speed4_%j.out
cd /path/to/work/kaggle-farm
export PYTHONUNBUFFERED=1
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
/path/to/work/envs/venv-bw/bin/python scripts/arch_speed.py \
    --config configs/bc10m_ch8.yaml --envs 2048 --iters 12 \
    --arms 160:4:2.0:0:4,320:8:2.0:0:8,448:8:2.0:0:8,512:8:2.0:0:4,384:8:2.0:0:10,640:8:2.0:0:10,576:8:2.0:0:12,768:8:2.0:0:6
echo "ARCH SPEED 4 DONE"

#!/bin/sh
# bc8_4q: 2M clone (bc6_ch8 net: flat d160 / 4 heads / depth 4) on bc/shards8
# (ladder days 09-22/23), ONLY seats that reached 4 quads, the bc4q recipe
# (every 4-quad seat, select money with no money floor).
#SBATCH -A your-account
#SBATCH -p hopper
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH -t 12:00:00
#SBATCH --output=cluster/bc8_4q_train_%j.out
cd /path/to/work/kaggle-farm
export PYTHONUNBUFFERED=1
VE=/path/to/work/envs/venv-bw
date
$VE/bin/python scripts/bc_train2.py --shards bc/shards8 --model-config configs/bc6_ch8.yaml \
    --out runs/bc8_4q_clone.pt --min-quads 4 --select money --clone-money 0 \
    --val-mode episode --epochs 12 --batch 512
echo 'BC8 4Q TRAIN DONE'; date

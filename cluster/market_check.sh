#!/bin/sh
# The trainer's eval (market "static") says bc6_noch8 u2000 beats the u2650
# reference 72%; roundrobin (market "fast") says it loses to l99 u2000 95%.
# Same pairs, both markets, through the same harness. Argument: fast|static.
#SBATCH -A your-account
#SBATCH -p hopper
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH -t 03:00:00
#SBATCH --output=cluster/market_check_%j.out
cd /path/to/work/kaggle-farm
export PYTHONUNBUFFERED=1
V=/path/to/work/envs/venv-bw/bin/python
M=$1
echo "############ market=$M"
$V scripts/roundrobin.py --config configs/bc6_noch8.yaml --games 2048 --market $M \
    --ckpts noch8_u2000=runs/bc6_noch8/checkpoint_002000.pt \
            ref_2650=runs/l99h64_ref_2650.pt \
            l99_u2000=runs/bc3_l99_h64/checkpoint_002000.pt
echo "MARKET CHECK $M DONE"

#!/bin/sh
# bc7: the bc6_ch8 clone recipe on bc/shards6 (ladder days 09-18/19/20).
# the flat d160 / 4-head net (head_dim 40, on the fused-attention path).
# The two bc6 clones differ ONLY in reader channel 8: --no-opp-sell zeroes it
# in every shard AND in the saved stem column, so the noch8 clone computes the
# same function whether or not an env feeds the channel.
#SBATCH -A your-account
#SBATCH -p hopper
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH -t 12:00:00
#SBATCH --output=cluster/bc7_train_%j.out
cd /path/to/work/kaggle-farm
export PYTHONUNBUFFERED=1
VE=/path/to/work/envs/venv-bw
date
$VE/bin/python scripts/bc_train2.py --shards bc/shards6     --model-config configs/bc6_ch8.yaml     --out runs/bc7_ch8_clone_3d.pt     --select winner --val-mode episode --epochs 12 --batch 512
echo 'BC7 TRAIN DONE'; date

#!/bin/sh
# bc6_nomask: the bc6_ch8 clone recipe with NO verb legality masks (--no-masks).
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
#SBATCH --output=cluster/bc6_nomask_train_%j.out
cd /path/to/work/kaggle-farm
export PYTHONUNBUFFERED=1
VE=/path/to/work/envs/venv-bw
date
$VE/bin/python scripts/bc_train2.py --shards bc/shards5     --model-config configs/bc6_nomask.yaml     --out runs/bc6_nomask_clone_3d.pt --no-masks     --select winner --val-mode episode --epochs 12 --batch 512
echo 'BC6 nomask TRAIN DONE'; date

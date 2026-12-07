#!/bin/sh
# bc6_hidden: clone the WINNING seat of every kept episode from bc/shards5 into
# the d160 / 4-head net (head_dim 40, on the fused-attention path). Same
# recipe and same shards as bc5, so the only difference between the two bc6
# clones is the per-head hidden layer.
#SBATCH -A your-account
#SBATCH -p short-temporary
#SBATCH -w stud-3
#SBATCH --gres=gpu:rtx6000:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH -t 12:00:00
#SBATCH --output=cluster/bc6_hidden_train_%j.out
cd /path/to/work/kaggle-farm
export PYTHONUNBUFFERED=1
VE=/path/to/work/envs/venv-bw
date
$VE/bin/python scripts/bc_train2.py --shards bc/shards5     --model-config configs/bc6_hidden.yaml     --out runs/bc6_hidden_clone_3d.pt     --select winner --val-mode episode --epochs 12 --batch 512
echo 'BC6 hidden TRAIN DONE'; date

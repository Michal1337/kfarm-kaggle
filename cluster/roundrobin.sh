#!/bin/sh
# Round-robin between the parent and its three forks, plus the frozen
# champion weights, on the batched env. Training means could not separate
# them; playing them against each other can.
#SBATCH -A your-account
#SBATCH -p short-temporary
#SBATCH --gres=gpu:rtx6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH -t 02:00:00
#SBATCH --output=cluster/roundrobin_%j.out
cd /path/to/work/kaggle-farm
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
VENV=/path/to/work/envs/venv-bw
$VENV/bin/python -u scripts/roundrobin.py \
    --config configs/expV2streambc_h64.yaml --games 4096 \
    --ckpts \
      parent_h256=runs/expV2streambc/checkpoint_latest.pt \
      forkA_h64=runs/expV2streambc_h64/checkpoint_latest.pt \
      forkB_lr1e4=runs/expV2streambc_lr1e4/checkpoint_latest.pt \
      forkC_lv99=runs/expV2streambc_lv99/checkpoint_latest.pt \
      champion_1350=runs/h64_ref_frozen.pt \
      forkA_at1000=runs/expV2streambc_h64/checkpoint_001000.pt

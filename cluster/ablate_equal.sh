#!/bin/sh
# The forks head-to-head at EQUAL update counts. The earlier round-robin
# compared latest-vs-latest, where forkB/forkC had trained 380 fewer updates
# than the parent they forked from -- so their 99-100% losses were confounded
# with having stopped earlier. All four have a checkpoint at update 500.
#SBATCH -A your-account
#SBATCH -p short-temporary
#SBATCH --gres=gpu:rtx6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH -t 02:00:00
#SBATCH --output=cluster/ablate_equal_%j.out
cd /path/to/work/kaggle-farm
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
VENV=/path/to/work/envs/venv-bw
echo "=========== ALL FOUR AT UPDATE 500 (exactly equal) ==========="
$VENV/bin/python -u scripts/roundrobin.py \
    --config configs/expV2streambc_h64.yaml --games 4096 \
    --ckpts \
      parent_h256=runs/expV2streambc/checkpoint_000500.pt \
      forkA_h64=runs/expV2streambc_h64/checkpoint_000500.pt \
      forkB_lr1e4=runs/expV2streambc_lr1e4/checkpoint_000500.pt \
      forkC_lv99=runs/expV2streambc_lv99/checkpoint_000500.pt
echo
echo "=========== NEAR-EQUAL AT ~920-1000 (forkB/C are at their end) ==========="
$VENV/bin/python -u scripts/roundrobin.py \
    --config configs/expV2streambc_h64.yaml --games 4096 \
    --ckpts \
      parent_h256_1000=runs/expV2streambc/checkpoint_001000.pt \
      forkA_h64_1000=runs/expV2streambc_h64/checkpoint_001000.pt \
      forkB_lr1e4_917=runs/expV2streambc_lr1e4/checkpoint_latest.pt \
      forkC_lv99_921=runs/expV2streambc_lv99/checkpoint_latest.pt

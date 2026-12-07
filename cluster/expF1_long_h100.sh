#!/bin/sh
# expF1_long on 80GB H100s. The dgx A100s are 40GB, and n_envs 8192/rank +
# eval 16384 only fits until the FIRST PROMOTION activates the teacher — the
# teacher adds a second full forward inside collect_rollout and the run OOMs
# on the step after the gate (jobs 1752344 and 1752320 both died exactly
# there). Resumes rather than restarting: the update-50 checkpoint is fine.
#SBATCH -A your-account
#SBATCH -p hopper
#SBATCH --gres=gpu:h100:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH -t 24:00:00
#SBATCH --output=cluster/expF1_long_h100_%j.out
cd /path/to/work/kaggle-farm
CKPT=runs/expF1_long/checkpoint_latest.pt
export PYTHONUNBUFFERED=1 MASTER_ADDR=127.0.0.1 MASTER_PORT=29623 WORLD_SIZE=2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
VENV=.venv
if [ -f "$CKPT" ]; then RES="--resume $CKPT"; else RES=""; fi
RANK=0 LOCAL_RANK=0 $VENV/bin/python -u scripts/train_ppo.py \
    --config configs/expF1_long.yaml $RES &
RANK=1 LOCAL_RANK=1 $VENV/bin/python -u scripts/train_ppo.py \
    --config configs/expF1_long.yaml $RES &
wait

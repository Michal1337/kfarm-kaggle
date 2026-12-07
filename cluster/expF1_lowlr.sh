#!/bin/sh
# Fork of expF1_long with lr 1e-4. First launch seeds from fork_seed.pt (a
# snapshot of expF1_long's checkpoint); afterwards it continues from its own
# checkpoint_latest.pt, so this script doubles as its own resume leg.
# stud-3 = short-temporary Blackwell rtx6000 -> venv-bw, NOT .venv.
#SBATCH -A your-account
#SBATCH -p short-temporary
#SBATCH --gres=gpu:rtx6000:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH -t 03:00:00
#SBATCH --output=cluster/expF1_lowlr_%j.out
cd /path/to/work/kaggle-farm
if [ -f runs/expF1_lowlr/checkpoint_latest.pt ]; then
    CKPT=runs/expF1_lowlr/checkpoint_latest.pt
else
    CKPT=runs/expF1_lowlr/fork_seed.pt
fi
if [ ! -f "$CKPT" ]; then echo "no checkpoint at $CKPT"; exit 1; fi
export PYTHONUNBUFFERED=1 MASTER_ADDR=127.0.0.1 MASTER_PORT=29631 WORLD_SIZE=2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
VENV=/path/to/work/envs/venv-bw
RANK=0 LOCAL_RANK=0 $VENV/bin/python -u scripts/train_ppo.py \
    --config configs/expF1_lowlr.yaml --resume $CKPT &
RANK=1 LOCAL_RANK=1 $VENV/bin/python -u scripts/train_ppo.py \
    --config configs/expF1_lowlr.yaml --resume $CKPT &
wait

#!/bin/sh
# The two most recent submissions, head to head, from three different starts.
# Fixed opening said forkA(u3300) beats champion(u1350) 98.2%; the LADDER says
# forkA is ~450 rating points WORSE. If real mid-game starts reverse it, the
# overfit-to-one-line theory holds and we have a metric that tracks reality.
#SBATCH -A your-account
#SBATCH -p short-temporary
#SBATCH --gres=gpu:rtx6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH -t 02:00:00
#SBATCH --output=cluster/ladder_h2h_%j.out
cd /path/to/work/kaggle-farm
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
VENV=/path/to/work/envs/venv-bw
CK="sub16_champ_u1350=runs/h64_ref_frozen.pt sub17_forkA_u3300=runs/expV2streambc_h64/checkpoint_latest.pt"
echo "############ A) FIXED OPENING (what said 98.2%) ############"
$VENV/bin/python -u scripts/roundrobin.py --config configs/expV2streambc_h64.yaml \
    --games 4096 --ckpts $CK
echo
echo "############ B) 100% REAL LADDER START POSITIONS (days 7-12) ############"
$VENV/bin/python -u scripts/roundrobin.py --config configs/expV2streambc_h64.yaml \
    --games 4096 --ckpts $CK \
    --ref-bank bc/states/ladder_states_v2.pt --ref-frac 1.0
echo
echo "############ C) 50/50 MIX ############"
$VENV/bin/python -u scripts/roundrobin.py --config configs/expV2streambc_h64.yaml \
    --games 4096 --ckpts $CK \
    --ref-bank bc/states/ladder_states_v2.pt --ref-frac 0.5

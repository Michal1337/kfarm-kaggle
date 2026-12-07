#!/bin/sh
# Judge prodphi_d11ref on the game it ACTUALLY plays.
# Its training gate starts every eval episode from the fixed day-0 opening --
# a board this arm has never once seen, since it trains at ref_state_frac 1.0
# from day-11 positions. eval money 7,980 vs the reference's 121,000 measures
# that mismatch, not the policy.
# This plays it head to head FROM THE SAME DAY-11 BANK, where every agent
# starts with the third quad already bought. That is the question the arm
# exists to answer: given the space, can our policy use it better than the
# champion can?
#SBATCH -A your-account
#SBATCH -p short
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH -t 02:00:00
#SBATCH --output=cluster/d11_eval_%j.out
cd /path/to/work/kaggle-farm
export PYTHONUNBUFFERED=1
V=/path/to/work/envs/venv-bw/bin/python
echo "############ FROM DAY-11 LADDER POSITIONS (3 quads, the arm's own regime)"
$V -u scripts/roundrobin.py --config configs/prodphi_d11ref.yaml --games 2048 \
   --ref-bank bc/states/ladder_states_d11.pt --ref-frac 1.0 \
   --ckpts d11_u788=runs/prodphi_d11ref/checkpoint_latest.pt \
           champion=runs/h64_ref_frozen.pt \
           lr3e5_u2149=runs/prodphi_ladderref_lr3e5/checkpoint_latest.pt
echo
echo "############ FIXED DAY-0 OPENING (what its training gate measures)"
$V -u scripts/roundrobin.py --config configs/prodphi_d11ref.yaml --games 2048 \
   --ckpts d11_u788=runs/prodphi_d11ref/checkpoint_latest.pt \
           champion=runs/h64_ref_frozen.pt \
           lr3e5_u2149=runs/prodphi_ladderref_lr3e5/checkpoint_latest.pt

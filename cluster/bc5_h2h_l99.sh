#!/bin/sh
# The bc5 pair against the settled-recipe baseline at a matched update.
#   bc3_l99_h64  d=128, hidden heads, the recipe that produced our strongest
#                checkpoint -- but trained BEFORE reader channel 8 went live,
#                and before the tracker outflow cap and the shards5 rebuild.
# Its channel-8 column is neutralised automatically by roundrobin.py (it
# trained when that channel was a constant zero), so nothing to do here.
# Only the two pairs the running jobs do not already cover are played.
#SBATCH -A your-account
#SBATCH -p hopper
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH -t 03:00:00
#SBATCH --output=cluster/bc5_h2h_l99_%j.out
cd /path/to/work/kaggle-farm
export PYTHONUNBUFFERED=1
V=/path/to/work/envs/venv-bw/bin/python
U=$1
SRC=runs/bc3_l99_h64/checkpoint_$U.pt
A=runs/bc5_main/checkpoint_$U.pt
B=runs/bc5_flat/checkpoint_$U.pt
for f in $SRC $A $B; do
    [ -f "$f" ] || { echo "MISSING $f"; exit 1; }
done
echo "############ l99_h64 vs bc5_main at update $U"
$V scripts/roundrobin.py --config configs/bc5_main.yaml --games 4096 \
    --ckpts l99_u$U=$SRC main_u$U=$A
echo "############ l99_h64 vs bc5_flat at update $U"
$V scripts/roundrobin.py --config configs/bc5_main.yaml --games 4096 \
    --ckpts l99_u$U=$SRC flat_u$U=$B
echo "H2H bc5-vs-l99 $U DONE"

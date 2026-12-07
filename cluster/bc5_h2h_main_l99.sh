#!/bin/sh
# bc5_main against bc3_l99_h64 at a matched update, past the point where
# bc5_main collapsed (it was level at 500, then lost 94.6 at 1000). Only
# these two: bc5_flat has not reached 1500 yet.
# l99_h64's channel-8 column is neutralised automatically by roundrobin.py.
#SBATCH -A your-account
#SBATCH -p hopper
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH -t 03:00:00
#SBATCH --output=cluster/bc5_h2h_main_l99_%j.out
cd /path/to/work/kaggle-farm
export PYTHONUNBUFFERED=1
V=/path/to/work/envs/venv-bw/bin/python
U=$1
SRC=runs/bc3_l99_h64/checkpoint_$U.pt
A=runs/bc5_main/checkpoint_$U.pt
for f in $SRC $A; do
    [ -f "$f" ] || { echo "MISSING $f"; exit 1; }
done
echo "############ l99_h64 vs bc5_main at update $U"
$V scripts/roundrobin.py --config configs/bc5_main.yaml --games 4096 \
    --ckpts l99_u$U=$SRC main_u$U=$A
echo "H2H main-vs-l99 $U DONE"

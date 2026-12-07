#!/bin/sh
# bc7_phimax (max-efficiency value rules, bc7 clone) vs the old bc7 line
# (bc7_ch8) and the cap run (bc6_ch8_drop_cap) at a matched update. All three
# trained with the same obs/legality settings. 4096 games per pair, argmax.
#   sbatch --job-name=phimax_h2h_u1000 cluster/phimax_h2h.sh 001000
#SBATCH -A your-account
#SBATCH -p hopper
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH -t 03:00:00
#SBATCH --output=cluster/phimax_h2h_%j.out
cd /path/to/work/kaggle-farm
export PYTHONUNBUFFERED=1
V=/path/to/work/envs/venv-bw/bin/python
U=$1
A=runs/bc7_phimax/checkpoint_$U.pt; B=runs/bc7_ch8/checkpoint_$U.pt; C=runs/bc6_ch8_drop_cap/checkpoint_$U.pt
for i in $(seq 1 240); do [ -f "$A" ] && [ -f "$B" ] && [ -f "$C" ] && break; sleep 30; done
for f in $A $B $C; do [ -f "$f" ] || { echo "TIMED OUT waiting for $f"; exit 1; }; done
sleep 30
echo "############ bc7_phimax vs bc7_ch8 vs drop_cap at update $U"
$V scripts/roundrobin.py --config configs/bc6_ch8.yaml --games 4096 \
    --ckpts phimax_u$U=$A bc7_u$U=$B cap_u$U=$C
echo "PHIMAX H2H $U DONE"

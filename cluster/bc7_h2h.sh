#!/bin/sh
# New-days clone line (bc7_ch8) vs the old-days line (bc6_ch8) at a matched
# update, with drop_cap (a bc6_ch8 replicate) in the same table so the
# replicate band is visible next to the effect. 4096 games per pair.
#SBATCH -A your-account
#SBATCH -p hopper
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH -t 03:00:00
#SBATCH --output=cluster/bc7_h2h_%j.out
cd /path/to/work/kaggle-farm
export PYTHONUNBUFFERED=1
V=/path/to/work/envs/venv-bw/bin/python
U=$1
A=runs/bc7_ch8/checkpoint_$U.pt; B=runs/bc6_ch8/checkpoint_$U.pt; C=runs/bc6_ch8_drop_cap/checkpoint_$U.pt
for i in $(seq 1 240); do [ -f "$A" ] && [ -f "$B" ] && [ -f "$C" ] && break; sleep 30; done
for f in $A $B $C; do [ -f "$f" ] || { echo "TIMED OUT waiting for $f"; exit 1; }; done
sleep 30
echo "############ bc7 vs bc6 (and its replicate) at update $U"
$V scripts/roundrobin.py --config configs/bc6_ch8.yaml --games 4096 \
    --ckpts bc7_u$U=$A bc6_u$U=$B bc6rep_u$U=$C
echo "BC7 H2H $U DONE"

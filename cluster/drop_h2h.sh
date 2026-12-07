#!/bin/sh
# The two shed/tracker arms against bc6_ch8 at a matched update: three
# pairs, 4096 games each. Waits for the two live arms' snapshots.
#   drop_cap    DROP into a full shed legal, capped tracker
#   drop_nocap  DROP into a full shed legal, uncapped tracker
#   ch8         DROP forbidden, capped tracker (the run they branched from)
#SBATCH -A your-account
#SBATCH -p hopper-2
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH -t 03:00:00
#SBATCH --output=cluster/drop_h2h_%j.out
cd /path/to/work/kaggle-farm
export PYTHONUNBUFFERED=1
V=/path/to/work/envs/venv-bw/bin/python
U=$1
A=runs/bc6_ch8_drop_cap/checkpoint_$U.pt
B=runs/bc6_ch8_drop_nocap/checkpoint_$U.pt
C=runs/bc6_ch8/checkpoint_$U.pt
for i in $(seq 1 240); do [ -f "$A" ] && [ -f "$B" ] && [ -f "$C" ] && break; sleep 30; done
for f in $A $B $C; do [ -f "$f" ] || { echo "TIMED OUT waiting for $f"; exit 1; }; done
sleep 45
echo "############ drop arms vs bc6_ch8 at update $U"
$V scripts/roundrobin.py --config configs/bc6_ch8.yaml --games 4096 \
    --ckpts drop_cap_u$U=$A drop_nocap_u$U=$B ch8_u$U=$C
echo "DROP H2H $U DONE"

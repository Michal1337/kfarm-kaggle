#!/bin/sh
# l99_repro (the original recipe + clone on the CURRENT code) against the
# original bc3_l99_h64 at a matched update, plus the repro's -50 neighbour
# so a 50-update phase offset cannot be read as a code difference.
# The two bc6 arms join so the repro is placed against the same field the
# original was. The env feeds channel 8 (bc6_ch8 uses it); the pre-channel
# nets have their columns neutralised by roundrobin itself.
#SBATCH -A your-account
#SBATCH -p hopper
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH -t 03:00:00
#SBATCH --output=cluster/repro_h2h_%j.out
cd /path/to/work/kaggle-farm
export PYTHONUNBUFFERED=1
V=/path/to/work/envs/venv-bw/bin/python
U=$1; N=$(echo "$1" | sed "s/^0*//"); UM=$(printf %06d $((N - 50)))   # dash: no 10# prefix
O=runs/bc3_l99_h64/checkpoint_$U.pt
NEED="$O runs/l99_repro/checkpoint_$UM.pt runs/l99_repro/checkpoint_$U.pt runs/bc6_ch8/checkpoint_$U.pt runs/bc6_noch8/checkpoint_$U.pt"
for i in $(seq 1 240); do
    ok=1; for f in $NEED; do [ -f "$f" ] || ok=0; done
    [ $ok = 1 ] && break
    sleep 30
done
for f in $NEED; do [ -f "$f" ] || { echo "TIMED OUT waiting for $f"; exit 1; }; done
sleep 45
echo "############ original u$U vs repro u$UM / u$U vs bc6_ch8 / bc6_noch8 u$U"
$V scripts/roundrobin.py --config configs/bc6_ch8.yaml --games 4096 \
    --ckpts orig_u$U=$O repro_u$UM=runs/l99_repro/checkpoint_$UM.pt \
            repro_u$U=runs/l99_repro/checkpoint_$U.pt             ch8_u$U=runs/bc6_ch8/checkpoint_$U.pt noch8_u$U=runs/bc6_noch8/checkpoint_$U.pt
echo "REPRO H2H $U DONE"

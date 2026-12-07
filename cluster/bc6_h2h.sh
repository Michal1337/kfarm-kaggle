#!/bin/sh
# bc6_ch8 vs bc6_noch8 vs bc3_l99_h64 at a matched update. Three pairs, 4096
# games each, deterministic argmax, seats alternated. The env feeds channel 8;
# roundrobin.py builds each side at its own recorded architecture and
# neutralises l99_h64's untrained channel-8 column itself, so no hand steps.
#SBATCH -A your-account
#SBATCH -p hopper
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH -t 03:00:00
#SBATCH --output=cluster/bc6_h2h_%j.out
cd /path/to/work/kaggle-farm
export PYTHONUNBUFFERED=1
V=/path/to/work/envs/venv-bw/bin/python
U=$1
A=runs/bc6_ch8/checkpoint_$U.pt
B=runs/bc6_noch8/checkpoint_$U.pt
L=runs/bc3_l99_h64/checkpoint_$U.pt
for i in $(seq 1 120); do
    [ -f "$A" ] && [ -f "$B" ] && [ -f "$L" ] && break
    sleep 30
done
for f in $A $B $L; do [ -f "$f" ] || { echo "TIMED OUT waiting for $f"; exit 1; }; done
sleep 45
echo "############ bc6 pair vs l99_h64 at update $U"
$V scripts/roundrobin.py --config configs/bc6_ch8.yaml --games 4096 \
    --ckpts ch8_u$U=$A noch8_u$U=$B l99_u$U=$L
echo "H2H bc6 $U DONE"

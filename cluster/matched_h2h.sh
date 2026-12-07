#!/bin/sh
# One matched update U: bc6_ch8 vs bc6_noch8, plus bc3_l99_h64 at U when it
# has that snapshot (its run stopped at u2763). 4096 games per pair,
# deterministic, seats alternated. Each side at its recorded architecture;
# pre-channel-8 nets have their column neutralised by roundrobin itself.
#SBATCH -A your-account
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH -t 04:00:00
#SBATCH --output=cluster/matched_h2h_%j.out
cd /path/to/work/kaggle-farm
export PYTHONUNBUFFERED=1
V=/path/to/work/envs/venv-bw/bin/python
U=$1
A=runs/bc6_ch8/checkpoint_$U.pt
B=runs/bc6_noch8/checkpoint_$U.pt
L=runs/bc3_l99_h64/checkpoint_$U.pt
for f in $A $B; do [ -f "$f" ] || { echo "MISSING $f"; exit 1; }; done
CK="ch8_u$U=$A noch8_u$U=$B"
[ -f "$L" ] && CK="$CK l99_u$U=$L"
echo "############ matched update $U: $CK"
$V scripts/roundrobin.py --config configs/bc6_ch8.yaml --games 4096 --ckpts $CK
echo "MATCHED H2H $U DONE"

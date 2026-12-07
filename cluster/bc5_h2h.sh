#!/bin/sh
# bc5_main vs bc5_flat at a matched update, deterministic argmax, seats
# alternated, 4096 games. Both arms carry 1.81M parameters and the same
# recipe, same BC clone lineage (shards5) and the same eval reference; the
# ONLY difference is where the parameters sit:
#   bc5_main  d=128  mlp 4.0  heads have a hidden layer   (248k of 1.81M)
#   bc5_flat  d=152  mlp 2.0  heads go trunk -> output    (width instead)
# So this measures whether the head hidden layer earns its 49% share.
# Each side's architecture comes from its OWN runs/<name>/config.yaml.
#SBATCH -A your-account
#SBATCH -p hopper
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH -t 03:00:00
#SBATCH --output=cluster/bc5_h2h_%j.out
cd /path/to/work/kaggle-farm
export PYTHONUNBUFFERED=1
V=/path/to/work/envs/venv-bw/bin/python
U=$1
A=runs/bc5_main/checkpoint_$U.pt
B=runs/bc5_flat/checkpoint_$U.pt
for f in $A $B; do
    [ -f "$f" ] || { echo "MISSING $f"; exit 1; }
done
echo "############ bc5_main vs bc5_flat at update $U"
$V scripts/roundrobin.py --config configs/bc5_main.yaml --games 4096 \
    --ckpts main_u$U=$A flat_u$U=$B
echo "H2H bc5 $U DONE"

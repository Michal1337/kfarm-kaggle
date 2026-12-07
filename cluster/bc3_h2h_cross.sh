#!/bin/sh
# bc3_h2h_cross: D at update 1500 against A at 3000, 4000 and 5000.
# The question is whether D's advantage is only an early-phase effect or
# whether a 1500-update D already beats an A trained 2 to 3.3x longer. A at
# u3300 is the checkpoint that rated 3022 on the ladder, so u3000 and u4000
# bracket the best agent this project has produced.
# Deterministic argmax both sides, seats alternated, 4096 games per pair.
#SBATCH -A your-account
#SBATCH -p hopper
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH -t 03:00:00
#SBATCH --output=cluster/bc3_h2h_cross_%j.out
cd /path/to/work/kaggle-farm
export PYTHONUNBUFFERED=1
V=/path/to/work/envs/venv-bw/bin/python
for U in 003000 004000 005000; do
    echo "############ D_u1500 vs A_u$U"
    $V scripts/roundrobin.py --config configs/bc3_prodphi.yaml --games 4096         --ckpts D_u1500=runs/bc3_land_tile10/checkpoint_001500.pt                 A_u$U=runs/bc3_prodphi/checkpoint_$U.pt
done
echo "H2H CROSS DONE"

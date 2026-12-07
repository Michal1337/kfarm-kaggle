#!/bin/sh
# bc3_h2h_2000: final confirmation of the A/B/C ablation at matched update
# 2000, the deepest point all three reach (B stopped at u2020, C at u2021).
#   A bc3_prodphi        land ON   tile 0.9   (2 ranks x 8192)
#   B bc3_noland         land OFF  tile 1.0   (4 ranks x 4096)
#   C bc3_noland_tile09  land OFF  tile 0.9   (4 ranks x 4096)
# Deterministic argmax both sides, seats alternated, 4096 games per pair,
# market "fast" and no compile (the harness change that cut a pair from
# ~14 min to a few).
#SBATCH -A your-account
#SBATCH -p hopper
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH -t 04:00:00
#SBATCH --output=cluster/bc3_h2h_2000_%j.out
cd /path/to/work/kaggle-farm
export PYTHONUNBUFFERED=1
V=/path/to/work/envs/venv-bw/bin/python
U=002000
echo "############ MATCHED UPDATE $U (4.19B env steps each)"
$V scripts/roundrobin.py --config configs/bc3_prodphi.yaml --games 4096     --ckpts A_land=runs/bc3_prodphi/checkpoint_$U.pt             B_noland_t10=runs/bc3_noland/checkpoint_$U.pt             C_noland_t09=runs/bc3_noland_tile09/checkpoint_$U.pt
echo "H2H 2000 DONE"

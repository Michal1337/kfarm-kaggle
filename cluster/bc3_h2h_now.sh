#!/bin/sh
# bc3_h2h_now: the four arms at the FOUR matched updates that all of them
# already have (D was at u1572 when this was submitted, so 2000 is the only
# one missing). The watcher job handles 2000 once D writes it.
#   A bc3_prodphi        land ON   tile 0.9
#   B bc3_noland         land OFF  tile 1.0   (stopped u2020)
#   C bc3_noland_tile09  land OFF  tile 0.9   (stopped u2021)
#   D bc3_land_tile10    land ON   tile 1.0   (stopped at u2000 by the watcher)
# 6 pairs per update x 5 updates = 30 pairs, 4096 deterministic games each,
# seats alternated. All four carry 16384 total envs, so matched update ==
# matched env steps (2.10M/update).
#SBATCH -A your-account
#SBATCH -p hopper
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH -t 08:00:00
#SBATCH --output=cluster/bc3_h2h_now_%j.out
cd /path/to/work/kaggle-farm
export PYTHONUNBUFFERED=1
V=/path/to/work/envs/venv-bw/bin/python
for U in 000600 001000 001200 001500; do
    echo "############ MATCHED UPDATE $U"
    $V scripts/roundrobin.py --config configs/bc3_prodphi.yaml --games 4096         --ckpts A_land_t09=runs/bc3_prodphi/checkpoint_$U.pt                 B_noland_t10=runs/bc3_noland/checkpoint_$U.pt                 C_noland_t09=runs/bc3_noland_tile09/checkpoint_$U.pt                 D_land_t10=runs/bc3_land_tile10/checkpoint_$U.pt
done
echo "H2H ALL DONE"

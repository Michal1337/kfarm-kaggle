#!/bin/sh
# bc3_h2h: round-robin between the three ablation arms at MATCHED updates.
#   A bc3_prodphi        land ON   tile 0.9
#   B bc3_noland         land OFF  tile 1.0
#   C bc3_noland_tile09  land OFF  tile 0.9
# Deterministic argmax both sides, seats alternated, 4096 games per pair.
# Env dynamics are identical across the three configs (value_land and
# phi_tile_discount only enter phi, i.e. the reward, never the simulation),
# so A's config is a neutral referee for all of them.
#SBATCH -A your-account
#SBATCH -p hopper
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH -t 04:00:00
#SBATCH --output=cluster/bc3_h2h_%j.out
cd /path/to/work/kaggle-farm
export PYTHONUNBUFFERED=1
V=/path/to/work/envs/venv-bw/bin/python
for U in 000600 001000 001200; do
    echo "############ MATCHED UPDATE $U"
    $V scripts/roundrobin.py --config configs/bc3_prodphi.yaml --games 4096         --ckpts A_land=runs/bc3_prodphi/checkpoint_$U.pt                 B_noland_t10=runs/bc3_noland/checkpoint_$U.pt                 C_noland_t09=runs/bc3_noland_tile09/checkpoint_$U.pt
done
echo "H2H DONE"

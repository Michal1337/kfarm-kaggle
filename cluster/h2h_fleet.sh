#!/bin/sh
# Fleet round-robin in BOTH regimes. One start distribution alone measures
# which regime an agent trained in (champion went 95.1% -> 0.4% between
# day-0 and day-11 starts), so every pair plays from the fixed day-0
# opening AND from real top-ladder mid-game positions.
#SBATCH -A your-account
#SBATCH -p hopper-2
#SBATCH --gres=gpu:h200_3g.71gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH -t 04:00:00
#SBATCH --output=cluster/h2h_fleet_%j.out
cd /path/to/work/kaggle-farm
export PYTHONUNBUFFERED=1
V=/path/to/work/envs/venv-bw/bin/python
CK="--ckpts champ=runs/h64_ref_frozen_v3.pt \
    h64v3=runs/prodphi_d0to11_lam1_h64_v3obs/checkpoint_latest.pt \
    h256v3=runs/prodphi_d0to11_lam1_h256_v3obs/checkpoint_latest.pt \
    nosign=runs/prodphi_d0to11_lam1_h256_v3obs_nosign/checkpoint_latest.pt \
    lr3e5=runs/prodphi_ladderref_lr3e5/checkpoint_latest.pt"
echo "############ A) FIXED DAY-0 OPENING (deploy regime)"
$V -u scripts/roundrobin.py --config configs/prodphi_d0to11_lam1_h256_v3obs.yaml \
   --games 2048 $CK
echo
echo "############ B) REAL LADDER STARTS days 7-12 (frac 1.0, honest clock)"
$V -u scripts/roundrobin.py --config configs/prodphi_d0to11_lam1_h256_v3obs.yaml \
   --games 2048 --ref-bank bc/states/ladder_states_v3.pt --ref-frac 1.0 $CK

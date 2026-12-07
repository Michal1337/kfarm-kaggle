#!/bin/sh
# lr3e5 beat prodphi_d11ref 92.3% from day-11 positions -- but at u2149 vs
# u788, nearly 3x the updates. Same env steps per iteration in both arms, so
# iteration IS the fair compute axis. Compare at u500 and u1000, in d11's OWN
# regime (day-11 starts, every agent holding the third quad), plus the current
# checkpoints for the trend.
#SBATCH -A your-account
#SBATCH -p short
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH -t 03:00:00
#SBATCH --output=cluster/matched_d11_%j.out
cd /path/to/work/kaggle-farm
export PYTHONUNBUFFERED=1
V=/path/to/work/envs/venv-bw/bin/python
B="--ref-bank bc/states/ladder_states_d11.pt --ref-frac 1.0"
for u in 000500 001000; do
  echo "############ MATCHED AT UPDATE ${u#00} (day-11 starts)"
  $V -u scripts/roundrobin.py --config configs/prodphi_d11ref.yaml --games 2048 $B \
     --ckpts d11_u${u#00}=runs/prodphi_d11ref/checkpoint_${u}.pt \
             lr3e5_u${u#00}=runs/prodphi_ladderref_lr3e5/checkpoint_${u}.pt
  echo
done
echo "############ CURRENT (unmatched: d11 ~u1052 vs lr3e5 ~u2399)"
$V -u scripts/roundrobin.py --config configs/prodphi_d11ref.yaml --games 2048 $B \
   --ckpts d11_latest=runs/prodphi_d11ref/checkpoint_latest.pt \
           lr3e5_latest=runs/prodphi_ladderref_lr3e5/checkpoint_latest.pt

#!/bin/sh
# bc8: the two ladder days where 4-quad play took over (09-22: 34% of games
# with a 4-quad seat, 09-23: 61%) -> bc/shards8, same builder and coarse
# filter as bc7 (a seat banked >= 60k), 4 strided workers per day.
#SBATCH -A your-account
#SBATCH -p short
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH -t 12:00:00
#SBATCH --output=cluster/bc8_4q_build_%j.out
cd /path/to/work/kaggle-farm
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1
VE=/path/to/work/envs/venv-eval
DAYS="2026-09-22 2026-09-23"
mkdir -p bc/shards8
date
for d in $DAYS; do
    echo "$d: $(ls bc/ladder/$d/*.json | wc -l) episodes"
    for k in 0 1 2 3; do
        $VE/bin/python scripts/build_bc_dataset2.py --episodes "bc/ladder/$d" --out bc/shards8 --min-money 60000 --stride 4 --offset $k &
    done
done
wait
echo "BC8 BUILD DONE: $(ls bc/shards8 | wc -l) shards"; du -sh bc/shards8; date

#!/bin/sh
# Wait for the 09-24 ladder dump (Kaggle publishes each day at ~00:10 UTC the
# next day), download it and build it into bc/shards8 next to 09-22/23.
# Polls every 20 min; the retrain job depends on this one succeeding.
#SBATCH -A your-account
#SBATCH -p short
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH -t 23:00:00
#SBATCH --output=cluster/bc8_4q_day3_build_%j.out
cd /path/to/work/kaggle-farm
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1
KG=/path/to/work/venvs/venv-kaggle/bin/kaggle
VE=/path/to/work/envs/venv-eval
NEW=2026-09-24
mkdir -p bc/ladder/$NEW bc/shards8
n=0
while [ -z "$(ls bc/ladder/$NEW/*.json 2>/dev/null)" ]; do
    date
    if $KG datasets download "kaggle/kaggriculture-episodes-$NEW" -p "bc/ladder/$NEW" --unzip; then
        break
    fi
    n=$((n + 1))
    [ $n -ge 66 ] && { echo "no dump for $NEW after 22 h"; exit 1; }
    sleep 1200
done
echo "$NEW: $(ls bc/ladder/$NEW/*.json | wc -l) episodes"; date
$VE/bin/python scripts/count_4q.py bc/ladder/$NEW
for k in 0 1 2 3 4 5 6 7; do
    $VE/bin/python scripts/build_bc_dataset2.py --episodes "bc/ladder/$NEW" --out bc/shards8 --min-money 60000 --stride 8 --offset $k &
done
wait
echo "BC8 DAY3 BUILD DONE: $(ls bc/shards8 | wc -l) shards"; du -sh bc/shards8; date

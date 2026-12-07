#!/bin/sh
# bc7: the three NEWEST ladder days (09-18/19/20) -> bc/shards6 with the
# current builder (capped tracker, channel 8 live), same coarse filter as
# bc3/bc5 (a seat banked >= 60k), 4 strided workers per day. Self-resuming.
# The kaggle CLI lives in venvs/venv-kaggle; the builder runs in venv-eval.
#SBATCH -A your-account
#SBATCH -p short
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH -t 12:00:00
#SBATCH --output=cluster/bc7_fetch_build_%j.out
cd /path/to/work/kaggle-farm
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1
KG=/path/to/work/venvs/venv-kaggle/bin/kaggle
VE=/path/to/work/envs/venv-eval
DAYS="2026-09-18 2026-09-19 2026-09-20"
mkdir -p bc/ladder bc/shards6
date
for d in $DAYS; do
    if [ ! -d "bc/ladder/$d" ] || [ -z "$(ls bc/ladder/$d 2>/dev/null)" ]; then
        echo "DOWNLOAD $d"
        $KG datasets download "kaggle/kaggriculture-episodes-$d" -p "bc/ladder/$d" --unzip || exit 1
    fi
    echo "$d: $(ls bc/ladder/$d/*.json | wc -l) episodes"
done
echo "DOWNLOADS DONE"; date
for d in $DAYS; do
    for k in 0 1 2 3; do
        $VE/bin/python scripts/build_bc_dataset2.py --episodes "bc/ladder/$d" --out bc/shards6 --min-money 60000 --stride 4 --offset $k &
    done
done
wait
echo "BC7 BUILD DONE"; date
ls bc/shards6 | wc -l; du -sh bc/shards6

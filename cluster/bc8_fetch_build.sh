#!/bin/sh
# The newest three ladder days for the 33M clone: 09-19/20/21 -> bc/shards7.
# 09-21 is fetched and built here; 09-19 and 09-20 are already in
# bc/shards6 (built with the same builder) and are HARDLINKED in, matched
# by episode id against their ladder-day directories. Self-resuming.
#SBATCH -A your-account
#SBATCH -p short
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH -t 12:00:00
#SBATCH --output=cluster/bc8_fetch_build_%j.out
cd /path/to/work/kaggle-farm
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1
KG=/path/to/work/venvs/venv-kaggle/bin/kaggle
VE=/path/to/work/envs/venv-eval
NEW=2026-09-21
mkdir -p bc/ladder bc/shards7
date
if [ ! -d "bc/ladder/$NEW" ] || [ -z "$(ls bc/ladder/$NEW 2>/dev/null)" ]; then
    echo "DOWNLOAD $NEW"
    $KG datasets download "kaggle/kaggriculture-episodes-$NEW" -p "bc/ladder/$NEW" --unzip || exit 1
fi
echo "$NEW: $(ls bc/ladder/$NEW/*.json | wc -l) episodes"
for k in 0 1 2 3; do
    $VE/bin/python scripts/build_bc_dataset2.py --episodes "bc/ladder/$NEW" --out bc/shards7 --min-money 60000 --stride 4 --offset $k &
done
wait
echo "built $NEW: $(ls bc/shards7 | wc -l) shards"
for d in 2026-09-19 2026-09-20; do
    n=0
    for j in bc/ladder/$d/*.json; do
        id=$(basename $j .json)
        [ -f bc/shards6/$id.pt ] && [ ! -e bc/shards7/$id.pt ] && ln bc/shards6/$id.pt bc/shards7/$id.pt && n=$((n + 1))
    done
    echo "linked $n shards from $d"
done
echo "BC8 BUILD DONE: $(ls bc/shards7 | wc -l) shards total"; du -sh bc/shards7; date

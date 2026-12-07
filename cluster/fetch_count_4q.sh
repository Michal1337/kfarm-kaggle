#!/bin/sh
# Download the 09-23 ladder day (and 09-24 if it is out yet), then count the
# games with a 4-quad seat on the recent days.
#SBATCH -A your-account
#SBATCH -p short
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH -t 03:00:00
#SBATCH --output=cluster/fetch_count_4q_%j.out
cd /path/to/work/kaggle-farm
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1
KG=/path/to/work/venvs/venv-kaggle/bin/kaggle
VE=/path/to/work/envs/venv-eval
for NEW in 2026-09-23 2026-09-24; do
    if [ ! -d "bc/ladder/$NEW" ] || [ -z "$(ls bc/ladder/$NEW/*.json 2>/dev/null)" ]; then
        echo "DOWNLOAD $NEW"
        $KG datasets download "kaggle/kaggriculture-episodes-$NEW" -p "bc/ladder/$NEW" --unzip \
            || echo "no dump for $NEW yet"
    fi
    echo "$NEW: $(ls bc/ladder/$NEW/*.json 2>/dev/null | wc -l) episodes"
done
$VE/bin/python scripts/count_4q.py bc/ladder/2026-09-19 bc/ladder/2026-09-20 bc/ladder/2026-09-21 \
    bc/ladder/2026-09-22 bc/ladder/2026-09-23 bc/ladder/2026-09-24

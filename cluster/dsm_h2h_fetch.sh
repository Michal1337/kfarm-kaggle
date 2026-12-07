#!/bin/sh
# Download the 09-22 ladder dump, find DSM vs Majkel1337 games (file headers
# only) and replay them through the engine, both seats reported.
#SBATCH -A your-account
#SBATCH -p short
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH -t 03:00:00
#SBATCH --output=cluster/dsm_h2h_%j.out
cd /path/to/work/kaggle-farm
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1
KG=/path/to/work/venvs/venv-kaggle/bin/kaggle
VE=/path/to/work/envs/venv-eval
d=2026-09-22
if [ ! -d "bc/ladder/$d" ] || [ -z "$(ls bc/ladder/$d 2>/dev/null)" ]; then
    $KG datasets download "kaggle/kaggriculture-episodes-$d" -p "bc/ladder/$d" --unzip || exit 1
fi
echo "$d: $(ls bc/ladder/$d/*.json | wc -l) episodes"
mkdir -p cluster/replay
for f in bc/ladder/$d/*.json bc/ladder/2026-09-2[01]/*.json; do
    h=$(head -c 3000 "$f")
    echo "$h" | grep -q '"DSM"' && echo "$h" | grep -q '"Majkel1337"' && echo "$f"
done > cluster/replay/eps_h2h.txt
echo "DSM vs Majkel1337 games found: $(wc -l < cluster/replay/eps_h2h.txt)"
[ -s cluster/replay/eps_h2h.txt ] && $VE/bin/python scripts/replay_decompose.py --list cluster/replay/eps_h2h.txt --team DSM --team Majkel1337 --out cluster/replay/rows_h2h.json --workers 16
echo "H2H FETCH DONE"

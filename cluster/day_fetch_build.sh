#!/bin/sh
# Fetch one ladder day FILE BY FILE (the dataset's zip is 404 while Kaggle
# still builds it; single files download fine), then count 4-quad games and
# build the day into bc/shards8 with NO money filter (seats are chosen at
# training time, by team).
#   sbatch cluster/day_fetch_build.sh 2026-09-24
#SBATCH -A your-account
#SBATCH -p short
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH -t 12:00:00
#SBATCH --output=cluster/day_fetch_build_%j.out
cd /path/to/work/kaggle-farm
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1
KG=/path/to/work/venvs/venv-kaggle/bin/kaggle
VE=/path/to/work/envs/venv-eval
DAY=${1:?usage: day_fetch_build.sh YYYY-MM-DD}
DS=kaggle/kaggriculture-episodes-$DAY
D=bc/ladder/$DAY
mkdir -p $D bc/shards8
L=$D.files
# an existing non-empty list is reused (the dataset API rate-limits: 429)
[ -s $L ] && tok=done || { : > $L; tok=""; }
while [ "$tok" != done ]; do
    if [ -n "$tok" ]; then out=$($KG datasets files $DS --csv --page-size 200 --page-token "$tok")
    else out=$($KG datasets files $DS --csv --page-size 200); fi
    printf '%s\n' "$out" | grep -E '^[0-9]+\.json,' | cut -d, -f1 >> $L
    tok=$(printf '%s\n' "$out" | sed -n 's/^Next Page Token = //p')
    [ -n "$tok" ] || break
done
echo "$DAY: $(wc -l < $L) files listed"; date
# Files come from Kaggle's public episode store (identical JSON to the dataset
# copy, checked on 112648567; the dataset API 429s single-file downloads).
# 6 in parallel; skip files already on disk; two passes for stragglers.
for pass in 1 2; do
    # a file cut off mid-download (cancelled job) does not end in "}": refetch it
    for f in $D/*.json; do [ -s "$f" ] && [ "$(tail -c 1 "$f")" != "}" ] && rm -f "$f"; done
    while read f; do [ -s $D/$f ] || echo $f; done < $L | \
        xargs -P 6 -I{} sh -c "curl -s -f -L --retry 5 --retry-delay 3 -A 'Mozilla/5.0' -o $D/{}.part https://www.kaggleusercontent.com/episodes/{} && mv $D/{}.part $D/{} || { rm -f $D/{}.part; echo 'FAILED {}'; }"
done
echo "$DAY: $(ls $D/*.json | wc -l) episodes on disk, $(du -sh $D | cut -f1)"; date
$VE/bin/python scripts/count_4q.py $D
for k in 0 1 2 3 4 5 6 7; do
    $VE/bin/python scripts/build_bc_dataset2.py --episodes "$D" --out bc/shards8 --min-money 0 --stride 8 --offset $k &
done
wait
echo "DAY FETCH BUILD DONE: $(ls bc/shards8 | wc -l) shards"; du -sh bc/shards8; date

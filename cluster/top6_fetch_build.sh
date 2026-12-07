#!/bin/sh
# The current top-6 teams' ladder games (09-22..09-25, deduplicated by episode
# id across each team's submissions and across teams, minus games already on
# disk; list from scripts/top_subs_list.py) from Kaggle's public episode store,
# then per-team 4-quad use and shards into bc/shards8 with NO money filter.
#   sbatch cluster/top6_fetch_build.sh cluster/replay/top6_new_ids.txt
#SBATCH -A your-account
#SBATCH -p short
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH -t 23:00:00
#SBATCH --output=cluster/top6_fetch_build_%j.out
cd /path/to/work/kaggle-farm
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 PYTHONIOENCODING=utf-8
VE=/path/to/work/envs/venv-eval
L=${1:?usage: top6_fetch_build.sh IDS_FILE}
D=bc/ladder/top6
mkdir -p $D bc/shards8
echo "$(wc -l < $L) games listed"; date
for pass in 1 2; do
    # a file cut off mid-download does not end in "}": refetch it
    for f in $D/*.json; do [ -s "$f" ] && [ "$(tail -c 1 "$f")" != "}" ] && rm -f "$f"; done
    while read id day; do [ -s $D/$id.json ] || echo $id; done < $L | \
        xargs -P 6 -I{} sh -c "curl -s -f -L --retry 5 --retry-delay 3 -A 'Mozilla/5.0' -o $D/{}.json.part https://www.kaggleusercontent.com/episodes/{}.json && mv $D/{}.json.part $D/{}.json || { rm -f $D/{}.json.part; echo 'FAILED {}'; }"
done
echo "$(ls $D/*.json | wc -l) games on disk, $(du -sh $D | cut -f1)"; date
$VE/bin/python scripts/top_teams_4q.py cluster/replay/top6_teams.json $D
for k in $(seq 0 15); do
    $VE/bin/python scripts/build_bc_dataset2.py --episodes "$D" --out bc/shards8 --min-money 0 --stride 16 --offset $k &
done
wait
echo "TOP6 FETCH BUILD DONE: $(ls bc/shards8 | wc -l) shards"; du -sh bc/shards8; date

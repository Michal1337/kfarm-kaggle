#!/bin/sh
# Download every ladder game of one submission from Kaggle's public episode
# store and replay them through the engine (land days, spend, hires, sales).
# Arg: submission id; the episode ids are in cluster/replay/dsm_<id>_ids.txt
#   sbatch cluster/dsm_sub_fetch.sh 56463942
#SBATCH -A your-account
#SBATCH -p short
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH -t 02:00:00
#SBATCH --output=cluster/dsm_sub_fetch_%j.out
cd /path/to/work/kaggle-farm
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1
VE=/path/to/work/envs/venv-eval
SID=$1
D=bc/ladder/sub_$SID
mkdir -p $D
while read id day; do
    [ -s $D/$id.json ] || curl -s -L --retry 3 -A "Mozilla/5.0" -o $D/$id.json \
        "https://www.kaggleusercontent.com/episodes/$id.json"
done < cluster/replay/dsm_${SID}_ids.txt
ls $D/*.json > cluster/replay/eps_sub_$SID.txt
echo "downloaded $(wc -l < cluster/replay/eps_sub_$SID.txt) episodes, $(du -sh $D | cut -f1)"
$VE/bin/python scripts/replay_decompose.py --list cluster/replay/eps_sub_$SID.txt --team DSM \
    --out cluster/replay/rows_sub_$SID.json --workers 16
echo "SUB FETCH DONE"

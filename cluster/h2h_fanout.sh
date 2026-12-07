#!/bin/sh
# Fan a round robin out: one Slurm job per pair on hopper's H100s, then a
# collation job that prints the standard table into cluster/<tag>_table.txt.
# Usage (login node): sh cluster/h2h_fanout.sh TAG CONFIG [--anchor NAME] NAME=path ...
cd /path/to/work/kaggle-farm
TAG=$1; CFG=$2; shift 2
rm -f cluster/pair_${TAG}_*.out
IDS=""
python3 scripts/h2h_pairs.py "$@" | while read -r a b; do
    sbatch --parsable --job-name=p_$TAG --output=cluster/pair_${TAG}_%j.out cluster/h2h_pair.sh --config $CFG $a $b
done > /tmp/fan_$TAG.ids
IDS=$(tr '\n' ':' < /tmp/fan_$TAG.ids | sed 's/:$//')
N=$(wc -l < /tmp/fan_$TAG.ids)
sbatch --parsable --job-name=t_$TAG --dependency=afterany:$IDS -p short --cpus-per-task=1 --mem=1G -t 00:05:00 \
    --output=cluster/${TAG}_table.txt \
    --wrap="cd /path/to/work/kaggle-farm && python3 scripts/h2h_collate.py 'cluster/pair_${TAG}_*.out' && echo TABLE DONE" > /dev/null
echo "$TAG: $N pair jobs + collation -> cluster/${TAG}_table.txt"

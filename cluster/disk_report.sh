#!/bin/sh
# Disk use of every run / BC directory in both repos, measured in parallel.
#   sbatch cluster/disk_report.sh
#SBATCH -A your-account
#SBATCH -p short
#SBATCH --cpus-per-task=16
#SBATCH --mem=8G
#SBATCH -t 01:00:00
#SBATCH --output=cluster/disk_report_%j.out
cd /path/to/work
for d in kaggle-farm/runs/* kaggle-farm-intents/runs/* kaggle-farm/bc/* kaggle-farm-intents/bc/* \
         kaggle-farm/bc/ladder/* ./*; do
    [ -d "$d" ] && echo "$d"
done | xargs -P 16 -I{} du -s --block-size=1M {} 2>/dev/null | sort -n > /tmp/disk_$$.txt
echo "== directories over 1 GB (MB, path)"
awk '$1 >= 1024' /tmp/disk_$$.txt
echo "== checkpoint counts per run"
for d in kaggle-farm/runs/* kaggle-farm-intents/runs/*; do
    [ -d "$d" ] || continue
    n=$(ls "$d" 2>/dev/null | grep -c '^checkpoint_0.*\.pt$')
    [ "$n" -gt 0 ] && echo "$n $(ls -t "$d"/*.pt 2>/dev/null | head -1 | xargs -r stat -c %y | cut -c1-16) $d"
done | sort -n
rm -f /tmp/disk_$$.txt
echo "DISK REPORT DONE"

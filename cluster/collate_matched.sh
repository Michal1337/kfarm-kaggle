#!/bin/sh
#SBATCH -A your-account
#SBATCH -p short
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH -t 00:05:00
#SBATCH --output=cluster/matched_table.txt
cd /path/to/work/kaggle-farm
python3 scripts/collate_matched.py
echo "COLLATE DONE"

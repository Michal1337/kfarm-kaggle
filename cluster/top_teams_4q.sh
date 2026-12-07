#!/bin/sh
# Per top team: 4-quad share, 4th-quad day and SE tile use, money, games won.
#   sbatch cluster/top_teams_4q.sh TEAMS_JSON DIR [DIR ...]
#SBATCH -A your-account
#SBATCH -p short
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH -t 02:00:00
#SBATCH --output=cluster/top_teams_4q_%j.out
cd /path/to/work/kaggle-farm
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 PYTHONIOENCODING=utf-8
/path/to/work/envs/venv-eval/bin/python scripts/top_teams_4q.py "$@"

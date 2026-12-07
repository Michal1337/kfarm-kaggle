#!/bin/sh
# One pair of a fanned-out round robin. Args: --config CFG A=path B=path
#SBATCH -A your-account
#SBATCH -p hopper
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH -t 01:00:00
#SBATCH --output=cluster/pair_%j.out
cd /path/to/work/kaggle-farm
export PYTHONUNBUFFERED=1
CFG=$2; shift 2
/path/to/work/envs/venv-bw/bin/python scripts/roundrobin.py --config $CFG --games 4096 --ckpts "$@"
echo "PAIR DONE"

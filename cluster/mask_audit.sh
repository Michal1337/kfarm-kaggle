#!/bin/sh
# One game of the mask audit per job (CPU only). Argument: game index.
#SBATCH -A your-account
#SBATCH -p short
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH -t 04:00:00
#SBATCH --output=cluster/mask_audit_%j.out
cd /path/to/work/kaggle-farm
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
G=$1
/path/to/work/envs/venv-eval/bin/python scripts/mask_audit.py \
    --weights runs/bc6_noch8/checkpoint_last_best.pt --games 1 --steps 720 --seed0 $((9000 + G))
echo "MASK AUDIT $G DONE"

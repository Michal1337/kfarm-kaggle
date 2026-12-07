#!/bin/sh
# Run one analysis script on a CPU node (venv-eval).
#   sbatch cluster/py_cpu.sh scripts/<script>.py [args...]
#SBATCH -A your-account
#SBATCH -p short
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH -t 02:00:00
#SBATCH --output=cluster/py_cpu_%j.out
cd /path/to/work/kaggle-farm
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 PYTHONIOENCODING=utf-8
/path/to/work/envs/venv-eval/bin/python "$@"

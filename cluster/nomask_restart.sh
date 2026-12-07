#!/bin/sh
# Fresh start of bc6_nomask from the NO-MASK clone once its BC has finished
# (chained with afterok), then the normal launcher.
#SBATCH -A your-account
#SBATCH -p hopper-2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH -t 24:00:00
#SBATCH --output=cluster/%x_%j.out
cd /path/to/work/kaggle-farm
[ -f runs/bc6_nomask_clone_3d.pt ] || { echo "no clone"; exit 1; }
rm -rf runs/bc6_nomask && mkdir -p runs/bc6_nomask
cp runs/bc6_nomask_clone_3d.pt runs/bc6_nomask/checkpoint_latest.pt
exec sh cluster/train.sh configs/bc6_nomask.yaml

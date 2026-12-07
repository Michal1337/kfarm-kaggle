#!/bin/sh
# Fresh start of bc7_ch8 from the bc7 clone (chained afterok its BC).
#SBATCH -A your-account
#SBATCH -p hopper-2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH -t 24:00:00
#SBATCH --output=cluster/%x_%j.out
cd /path/to/work/kaggle-farm
[ -f runs/bc7_ch8_clone_3d.pt ] || { echo "no clone"; exit 1; }
rm -rf runs/bc7_ch8 && mkdir -p runs/bc7_ch8
cp runs/bc7_ch8_clone_3d.pt runs/bc7_ch8/checkpoint_latest.pt
exec sh cluster/train.sh configs/bc7_ch8.yaml

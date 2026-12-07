#!/bin/sh
# The trainer's u50 eval says bc6_noch8 beats the u2650 reference 93.7% and
# holds it to 65k money; bc6_ch8, same clone recipe, shows 22.8% and 94k.
# Implausible for a clone 50 updates old. Replay both u50 snapshots against
# the same reference through the independent h2h path: if noch8 really does
# it here too the policy is real; if not, the trainer's eval env is wrong.
#SBATCH -A your-account
#SBATCH -p hopper
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH -t 01:00:00
#SBATCH --output=cluster/bc6_u50_check_%j.out
cd /path/to/work/kaggle-farm
export PYTHONUNBUFFERED=1
V=/path/to/work/envs/venv-bw/bin/python
$V scripts/roundrobin.py --config configs/bc6_ch8.yaml --games 4096 \
    --ckpts ref_2650=runs/l99h64_ref_2650.pt \
            ch8_u50=runs/bc6_ch8/checkpoint_000050.pt \
            noch8_u50=runs/bc6_noch8/checkpoint_000050.pt
echo "U50 CHECK DONE"

#!/bin/sh
# The exploration floor under real PPO updates: "land -> -1" drives land
# buying to 0 without a floor; with land_stage=0.004 it must settle at the
# floor (~0.002 per turn). Also "animal -> -1" with animal_gate=0.003.
#SBATCH -A your-account
#SBATCH -p hopper
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH -t 01:00:00
#SBATCH --output=cluster/floor_probe_%j.out
cd /path/to/work/kaggle-farm
export PYTHONUNBUFFERED=1
V=/path/to/work/envs/venv-bw/bin/python
C=configs/phimax_scratch_vl0.yaml
echo "############ land avoid WITH floor"
$V scripts/pipeline_probe.py --config $C --head land_stage --mode avoid --updates 40 --tag floor_land --floor land_stage=0.004,animal_gate=0.003
echo "############ animal avoid WITH floor"
$V scripts/pipeline_probe.py --config $C --head animal_gate --mode avoid --updates 40 --tag floor_anim --floor land_stage=0.004,animal_gate=0.003
echo "FLOOR PROBE DONE"

#!/bin/sh
# Learning-side checks: per-head entropy on identical states, then the real
# trainer on a synthetic reward with a known answer (hire / land), from random
# init and from the bc7 clone, with alignment and GAE-boundary checks.
#SBATCH -A your-account
#SBATCH -p hopper
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH -t 03:00:00
#SBATCH --output=cluster/pipeline_probe_%j.out
cd /path/to/work/kaggle-farm
export PYTHONUNBUFFERED=1
V=/path/to/work/envs/venv-bw/bin/python
C=configs/phimax_scratch_vl0.yaml
SO=$(ls runs/scratch_own_d160/checkpoint_latest.pt runs/scratch_own_d160/checkpoint_last_best.pt 2>/dev/null | head -1)
echo "############ PER-HEAD ENTROPY"
$V scripts/head_entropy.py --config configs/bc7_phimax.yaml \
    clone=runs/bc7_ch8_clone_3d.pt \
    phimax_u50=runs/bc7_phimax/checkpoint_000050.pt \
    phimax_u100=runs/bc7_phimax/checkpoint_000100.pt \
    phimax_u300=runs/bc7_phimax/checkpoint_000300.pt \
    scratch_own=${SO:-runs/none.pt} \
    scratch_vl0=runs/phimax_scratch_vl0/checkpoint_latest.pt
for spec in "hire avoid random" "hire seek random" "land_stage avoid random" "hire avoid clone"; do
    set -- $spec
    INIT=""; [ "$3" = "clone" ] && INIT="--init runs/bc7_ch8_clone_3d.pt"
    echo "############ PROBE head=$1 mode=$2 init=$3"
    $V scripts/pipeline_probe.py --config $C --head $1 --mode $2 $INIT --updates 40 --tag "$1_$2_$3"
done
echo "PIPELINE PROBE DONE"

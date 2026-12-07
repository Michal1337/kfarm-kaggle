#!/bin/sh
# bc3_h2h_ad2000: A vs D at matched update 2000, fired as soon as D writes
# that snapshot. D keeps training either way (the stop-watcher was cancelled).
#   A bc3_prodphi      land ON  tile 0.9   (stopped at u7000)
#   D bc3_land_tile10  land ON  tile 1.0   (still training)
# The pair the matched-update ablation keeps narrowing on: D won 99.9, 94.3,
# 90.2 and 87.9 percent at updates 600, 1000, 1200 and 1500, so 2000 is the
# next point on that curve. Deterministic argmax, seats alternated, 4096 games.
#SBATCH -A your-account
#SBATCH -p hopper
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH -t 03:00:00
#SBATCH --output=cluster/bc3_h2h_ad2000_%j.out
cd /path/to/work/kaggle-farm
export PYTHONUNBUFFERED=1
V=/path/to/work/envs/venv-bw/bin/python
CK=runs/bc3_land_tile10/checkpoint_002000.pt
echo "waiting for $CK"
for i in $(seq 1 120); do
    [ -f "$CK" ] && break
    sleep 60
done
if [ ! -f "$CK" ]; then echo "TIMED OUT waiting for D u2000"; exit 1; fi
sleep 45
echo "############ A_u2000 vs D_u2000"
$V scripts/roundrobin.py --config configs/bc3_prodphi.yaml --games 4096     --ckpts A_u2000=runs/bc3_prodphi/checkpoint_002000.pt             D_u2000=$CK
echo "H2H A-vs-D 2000 DONE"

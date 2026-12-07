#!/bin/sh
# bc3_h2h_1500: matched update 1500. A and B already have the checkpoint; C
# (bc3_noland_tile09) was at u1309 when this was queued, so the job runs the
# available A vs B pair first and then waits for C's checkpoint rather than
# idling a GPU up front.
#SBATCH -A your-account
#SBATCH -p hopper
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH -t 04:00:00
#SBATCH --output=cluster/bc3_h2h_1500_%j.out
cd /path/to/work/kaggle-farm
export PYTHONUNBUFFERED=1
V=/path/to/work/envs/venv-bw/bin/python
U=001500
echo "############ MATCHED UPDATE $U : A vs B (available now)"
$V scripts/roundrobin.py --config configs/bc3_prodphi.yaml --games 4096     --ckpts A_land=runs/bc3_prodphi/checkpoint_$U.pt             B_noland_t10=runs/bc3_noland/checkpoint_$U.pt
C=runs/bc3_noland_tile09/checkpoint_$U.pt
echo "############ waiting for $C"
for i in $(seq 1 120); do
    [ -f "$C" ] && break
    sleep 60
done
if [ -f "$C" ]; then
    sleep 30                       # let the write finish
    echo "############ MATCHED UPDATE $U : all three"
    $V scripts/roundrobin.py --config configs/bc3_prodphi.yaml --games 4096         --ckpts A_land=runs/bc3_prodphi/checkpoint_$U.pt                 B_noland_t10=runs/bc3_noland/checkpoint_$U.pt                 C_noland_t09=$C
else
    echo "C never reached $U within the wait window"
fi
echo "H2H 1500 DONE"

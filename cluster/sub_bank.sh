#!/bin/sh
# Start-state bank from every ladder game of one submission (downloaded by
# dsm_sub_fetch.sh), both seats, honest clock. Arg: submission id.
# Days 4-22, weighted to 5-12: the cash before and the use after the 2nd
# (day 6), 3rd (day 9) and 4th (day 10.2) quad purchases of DSM 56463942.
#   sbatch cluster/sub_bank.sh 56463942
#SBATCH -A your-account
#SBATCH -p short
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH -t 02:00:00
#SBATCH --output=cluster/sub_bank_%j.out
cd /path/to/work/kaggle-farm
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
SID=$1
DAYS="4:2,5:3,6:3,7:2,8:2,9:3,10:3,11:3,12:2,13:2,14:2,15:2,16:1,17:1,18:1,20:1,22:1"
/path/to/work/envs/venv-bw/bin/python scripts/extract_ladder_states.py \
    bc/ladder/sub_$SID bc/states/sub_${SID}_v1.pt 1000 30 0.0 "$DAYS"
/path/to/work/envs/venv-bw/bin/python - <<PYEOF
import torch
b = torch.load("bc/states/sub_${SID}_v1.pt")
q = b["quads"].long()                       # [n, 2]
d = b["day"].long()
print("states", q.shape[0], "day range", int(d.min()), "..", int(d.max()))
for k in (1, 2, 3, 4):
    print("seats owning %d quads: %.1f%%" % (k, 100 * float((q == k).float().mean())))
PYEOF
echo "SUB BANK DONE"

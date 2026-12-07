#!/bin/sh
# The two bc6 arms' LAST PROMOTED checkpoints against l99_h64 at its best
# (the u2650 reference) and at u2000 (the one that counters them), so the
# answer is not one matchup, plus A u6800 = sub40, the ladder leader and the
# last checkpoint the A run kept. 4096 games per pair, argmax, seats alternated.
#SBATCH -A your-account
#SBATCH -p hopper-2
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH -t 03:00:00
#SBATCH --output=cluster/lastbest_h2h_%j.out
cd /path/to/work/kaggle-farm
export PYTHONUNBUFFERED=1
V=/path/to/work/envs/venv-bw/bin/python
$V - <<'PY'
import torch
for n in ("bc6_ch8", "bc6_noch8"):
    ck = torch.load("runs/%s/checkpoint_last_best.pt" % n, map_location="cpu", weights_only=False)
    print("%s last_best: written at update %s, promotions %s" % (n, ck.get("update_idx"), ck.get("promotions")))
PY
$V scripts/roundrobin.py --config configs/bc6_ch8.yaml --games 4096 \
    --ckpts ch8_best=runs/bc6_ch8/checkpoint_last_best.pt \
            noch8_best=runs/bc6_noch8/checkpoint_last_best.pt \
            l99_2650=runs/l99h64_ref_2650.pt \
            l99_2000=runs/bc3_l99_h64/checkpoint_002000.pt             A_6800=runs/bc3_prodphi/checkpoint_006800.pt
echo "LASTBEST H2H DONE"

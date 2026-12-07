#!/bin/sh
# drop_cap's LAST PROMOTED checkpoint against the field: bc6_ch8 and
# bc6_noch8 last-bests, A u6800 (sub40) and l99_h64 u2650 (sub41).
# 4096 games per pair, argmax, seats alternated; each side at its own arch.
#SBATCH -A your-account
#SBATCH -p hopper-2
#SBATCH --gres=gpu:h200_3g.71gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH -t 04:00:00
#SBATCH --output=cluster/cap_h2h_%j.out
cd /path/to/work/kaggle-farm
export PYTHONUNBUFFERED=1
V=/path/to/work/envs/venv-bw/bin/python
$V - <<'PY'
import torch
ck = torch.load("runs/bc6_ch8_drop_cap/checkpoint_last_best.pt", map_location="cpu", weights_only=False)
print("drop_cap last_best: written at update %s, promotions %s" % (ck.get("update_idx"), ck.get("promotions")))
PY
$V scripts/roundrobin.py --config configs/bc6_ch8.yaml --games 4096 \
    --ckpts cap_best=runs/bc6_ch8_drop_cap/checkpoint_last_best.pt \
            ch8_best=runs/bc6_ch8/checkpoint_last_best.pt \
            noch8_best=runs/bc6_noch8/checkpoint_last_best.pt \
            A_6800=runs/bc3_prodphi/checkpoint_006800.pt \
            l99_2650=runs/l99h64_ref_2650.pt
echo "CAP H2H DONE"

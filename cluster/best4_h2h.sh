#!/bin/sh
# The four lines' last promoted checkpoints against each other: drop_cap
# (a bc6_ch8 replicate), bc6_ch8, bc6_noch8, the 11M bc10m_ch8, and bc7_ch8
# (new-days clone).
# 4096 games per pair, argmax, seats alternated, each at its own arch.
#SBATCH -A your-account
#SBATCH -p hopper
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH -t 03:00:00
#SBATCH --output=cluster/best4_h2h_%j.out
cd /path/to/work/kaggle-farm
export PYTHONUNBUFFERED=1
V=/path/to/work/envs/venv-bw/bin/python
$V - <<'PY'
import torch
for n in ("bc6_ch8_drop_cap", "bc6_ch8", "bc6_noch8", "bc10m_ch8", "bc7_ch8"):
    ck = torch.load("runs/%s/checkpoint_last_best.pt" % n, map_location="cpu", weights_only=False)
    print("%-18s last_best written at update %s, promotions %s" % (n, ck.get("update_idx"), ck.get("promotions")))
PY
$V scripts/roundrobin.py --config configs/bc6_ch8.yaml --games 4096 \
    --ckpts cap_best=runs/bc6_ch8_drop_cap/checkpoint_last_best.pt \
            ch8_best=runs/bc6_ch8/checkpoint_last_best.pt \
            noch8_best=runs/bc6_noch8/checkpoint_last_best.pt \
            m11_best=runs/bc10m_ch8/checkpoint_last_best.pt             bc7_best=runs/bc7_ch8/checkpoint_last_best.pt
echo "BEST4 H2H DONE"

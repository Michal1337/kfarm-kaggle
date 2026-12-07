#!/bin/sh
# Last promoted checkpoints: drop_cap, the 11M, bc6_ch8 (sub43), bc7_ch8.
# 4096 games per pair, argmax, seats alternated, each at its own arch.
#SBATCH -A your-account
#SBATCH -p hopper
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH -t 03:00:00
#SBATCH --output=cluster/best_h2h_%j.out
cd /path/to/work/kaggle-farm
export PYTHONUNBUFFERED=1
V=/path/to/work/envs/venv-bw/bin/python
$V - <<'PY'
import torch
for n in ("bc6_ch8_drop_cap", "bc10m_ch8", "bc6_ch8", "bc7_ch8"):
    ck = torch.load("runs/%s/checkpoint_last_best.pt" % n, map_location="cpu", weights_only=False)
    print("%-18s last_best written at update %s, promotions %s" % (n, ck.get("update_idx"), ck.get("promotions")))
PY
$V scripts/roundrobin.py --config configs/bc6_ch8.yaml --games 4096 \
    --ckpts cap_best=runs/bc6_ch8_drop_cap/checkpoint_last_best.pt \
            m11_best=runs/bc10m_ch8/checkpoint_last_best.pt \
            ch8_best=runs/bc6_ch8/checkpoint_last_best.pt \
            bc7_best=runs/bc7_ch8/checkpoint_last_best.pt
echo "BEST H2H DONE"

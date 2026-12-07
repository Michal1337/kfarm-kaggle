#!/bin/sh
#SBATCH -A your-account
#SBATCH -p hopper
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH -t 00:10:00
#SBATCH --output=cluster/check_bc6_%j.out
cd /path/to/work/kaggle-farm
/path/to/work/envs/venv-bw/bin/python - <<'PY'
import torch
from kfarm.rl.net import OPP_SELL_CH, STEM_READER_KEY, trained_with_opp_sell
for n in ("bc6_ch8", "bc6_noch8"):
    ck = torch.load("runs/%s_clone_3d.pt" % n, map_location="cpu", weights_only=False)
    w = ck["model"][STEM_READER_KEY]
    col = float(w[:, OPP_SELL_CH].abs().max())
    others = float(w[:, [c for c in range(w.shape[1]) if c != OPP_SELL_CH]].abs().max())
    print("%-10s trained_with_opp_sell=%-5s  col8 max|w|=%.4g  other cols max|w|=%.4g  bc_meta=%s"
          % (n, trained_with_opp_sell(ck), col, others,
             {k: ck["bc_meta"][k] for k in ("val_loss", "no_opp_sell") if k in ck["bc_meta"]}))
PY

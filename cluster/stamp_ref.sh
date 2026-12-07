#!/bin/sh
#SBATCH -A your-account
#SBATCH -p hopper
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH -t 00:10:00
#SBATCH --output=cluster/stamp_ref_%j.out
cd /path/to/work/kaggle-farm
V=/path/to/work/envs/venv-bw/bin/python
$V scripts/stamp_ckpt.py runs/l99h64_ref_2650.pt runs/l99h64_ref_2650.stamped.pt runs/bc3_l99_h64/config.yaml --opp-sell 0 \
  && mv runs/l99h64_ref_2650.pt runs/l99h64_ref_2650.unstamped.pt \
  && mv runs/l99h64_ref_2650.stamped.pt runs/l99h64_ref_2650.pt
$V - <<'PY'
import torch
from kfarm.rl.net import model_cfg_of, trained_with_opp_sell, ModelConfig
ck = torch.load("runs/l99h64_ref_2650.pt", map_location="cpu", weights_only=False)
mc = model_cfg_of(ck, ck["model"], ModelConfig(arch="v2", board_grid=5, embed_dim=160, depth=4, n_heads=4, mlp_ratio=2.0, mixture_k=4, amount_stats="sampled", aux_margin=False, head_hidden=False), tag="ref")
print("ref now builds as: d=%d depth=%d heads=%d mlp=%.1f head_hidden=%s; trained_with_opp_sell=%s"
      % (mc.embed_dim, mc.depth, mc.n_heads, mc.mlp_ratio, mc.head_hidden, trained_with_opp_sell(ck)))
PY
echo "STAMP DONE"

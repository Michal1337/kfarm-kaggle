"""Stamp a checkpoint with what every loader now expects to find inside it.

  model_cfg   the architecture (from a run config's model: section), so it is
              built exactly, n_heads included -- shapes cannot recover n_heads
  opp_sell    whether the model trained with reader channel 8 fed

Written for checkpoints that predate the markers (2026-09-18), in particular
runs/l99h64_ref_2650.pt, the eval reference: without model_cfg it was built
with the RUN's head count and played as a 4-head net inside the bc6 arms.

Usage: stamp_ckpt.py in.pt out.pt config.yaml [--opp-sell 0|1]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch

from kfarm.rl.net import model_cfg_from_yaml, model_cfg_record


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("config")
    ap.add_argument("--opp-sell", type=int, default=0,
                    help="1 if the model trained with channel 8 fed (default 0)")
    a = ap.parse_args()
    mc = model_cfg_from_yaml(a.config)
    ck = torch.load(a.src, map_location="cpu", weights_only=False)
    if not (isinstance(ck, dict) and "model" in ck):
        ck = {"model": ck}
    ck["model_cfg"] = model_cfg_record(mc)
    ck["opp_sell"] = bool(a.opp_sell)
    torch.save(ck, a.dst)
    print("%s -> %s: model_cfg d=%d depth=%d heads=%d mlp=%.1f head_hidden=%s, opp_sell=%s"
          % (a.src, a.dst, mc.embed_dim, mc.depth, mc.n_heads, mc.mlp_ratio,
             mc.head_hidden, bool(a.opp_sell)))


if __name__ == "__main__":
    main()

"""Neutralise reader channel 8 (the opponent's selling rate) in a checkpoint.

A model trained before 2026-09-15 saw a constant zero on that channel, so the
weight column reading it never received gradient and still holds its random
init. Running it in an env that feeds the channel pushes noise through those
weights. This zeroes that one column: the result is bit-identical on any state
to what the model computed during its own training.

MOSTLY OBSOLETE. The trainer (eval reference, opponent pool, teacher, resume)
and scripts/roundrobin.py now apply the same rule automatically via
kfarm.rl.net.align_opp_sell, deciding from the checkpoint's own marker. This
CLI remains for producing a standalone migrated file, which is how
runs/l99h64_ref_2650.pt was made.

Optimizer state is dropped; the result is a model-only checkpoint, which the
trainer's tolerant loader accepts.

Usage: migrate_opp_sell.py in.pt out.pt
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch

from kfarm.rl.net import (OPP_SELL_CH, STEM_READER_KEY,  # noqa: F401  (re-exported)
                          zero_opp_sell_column)

# kept as module-level names: tests and older scripts import them from here
KEY = STEM_READER_KEY
SELL_COL = OPP_SELL_CH


def migrate_state(st, tag):
    st = {(k[len("_orig_mod."):] if k.startswith("_orig_mod.") else k): v
          for k, v in st.items()}
    if STEM_READER_KEY not in st:
        raise SystemExit("%s: no %s in the state dict" % (tag, STEM_READER_KEY))
    return zero_opp_sell_column(st, tag)


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    src, dst = sys.argv[1], sys.argv[2]
    ck = torch.load(src, map_location="cpu", weights_only=False)
    if isinstance(ck, dict) and "model" in ck:
        out = {"model": migrate_state(ck["model"], "model"), "opp_sell": False}
        if ck.get("last_best") is not None:
            out["last_best"] = migrate_state(ck["last_best"], "last_best")
        for k in ("update", "bc_meta"):
            if k in ck:
                out[k] = ck[k]
    else:
        out = {"model": migrate_state(ck, "model"), "opp_sell": False}
    torch.save(out, dst)
    print("wrote", dst)


if __name__ == "__main__":
    main()

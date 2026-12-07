"""PPO training entry point.

Usage:
    python scripts/train_ppo.py --config configs/baseline.yaml
    python scripts/train_ppo.py --config configs/baseline.yaml --resume runs/baseline/checkpoint_latest.pt
"""

import argparse
import os
import sys
from pathlib import Path

# must be set before the first CUDA allocation: fragmentation was the cause of
# the N>=8192 rollout-buffer OOMs on A100-40GB
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kfarm.rl.config import TrainConfig
from kfarm.rl.ppo import PPOTrainer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--device", default=None, help="override config device")
    ap.add_argument("--updates", type=int, default=None, help="override total_updates")
    args = ap.parse_args()

    cfg = TrainConfig.from_yaml(args.config)
    if args.device:
        cfg.device = args.device
    if args.updates:
        cfg.ppo.total_updates = args.updates
    trainer = PPOTrainer(cfg)
    if args.resume:
        trainer.load_checkpoint(args.resume)
        print(f"resumed from {args.resume} at update {trainer.update_idx}")
    trainer.train()


if __name__ == "__main__":
    main()

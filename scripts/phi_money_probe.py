"""Phi-vs-money proxy diagnostic: is the wealth potential rewarding the
right thing near the end?

Plays N self-play games with a checkpoint and records, per seat:
  phi_714  — wealth (money + marked assets) BEFORE the liquidation burst
  phi_717  — wealth at the bell (unsold assets still marked)
  B_final  — banked coins at episode end
  won      — final money comparison

Output: CSV + quadrant partition + (if matplotlib) a scatter of phi vs B
colored by winner. The failure signature to look for: a populated
high-phi / low-B / LOSS quadrant — the potential crediting wealth that
never converts.

Usage: python scripts/phi_money_probe.py --ckpt <path> [--n 512]
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from kfarm.rl.config import TrainConfig, EnvConfig, PPOTrainConfig
from kfarm.rl.net import ModelConfig
from kfarm.rl.ppo import PPOTrainer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--n", type=int, default=512)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    cfg = TrainConfig(
        run_name="_phiprobe", device="auto",
        env=EnvConfig(backend="torch", n_envs=args.n, reward_mode="margin_econ",
                      margin_econ_symlog=True, seed0=args.seed, stagger=False),
        model=ModelConfig(arch="joint", embed_dim=128, depth=4, n_heads=8),
        ppo=PPOTrainConfig(total_updates=1, horizon=64, minibatch_size=8192,
                           bf16=True, compile=False, collect_graphs=False,
                           eval_every=10**9, checkpoint_every=10**9,
                           snapshot_every=0),
    )
    tr = PPOTrainer(cfg)
    tr.load_checkpoint(args.ckpt)
    print(f"ckpt: {args.ckpt} @ update {tr.update_idx}, {args.n} games")
    env = tr.env
    obs, masks = env.reset()
    tr.model.eval()
    with torch.no_grad():
        for t in range(719):
            with tr._autocast():
                out = tr.model.act(obs, masks)
            if t == 714:
                phi_714 = env._phi().clone()
            if t == 717:
                phi_717 = env._phi().clone()
            obs, masks, rew, dones, infos = env.step(out.actions)
            if bool(dones.any()):
                money = infos["money"].float()

    phi7 = phi_717.cpu().float()
    phi4 = phi_714.cpu().float()
    B = money.cpu()
    won = torch.zeros_like(B, dtype=torch.bool)
    won[:, 0] = B[:, 0] > B[:, 1]
    won[:, 1] = B[:, 1] > B[:, 0]

    p = phi7.flatten(); b = B.flatten(); w = won.flatten()
    out_dir = Path(args.out or (Path(args.ckpt).parent))
    csv = out_dir / "phi_money_probe.csv"
    with open(csv, "w") as f:
        f.write("phi_714,phi_717,money_final,won\n")
        for i in range(p.numel()):
            f.write(f"{phi4.flatten()[i]:.0f},{p[i]:.0f},{b[i]:.0f},{int(w[i])}\n")

    # quadrant partition at medians
    pm, bm = p.median(), b.median()
    print(f"\nmedians: phi_717={pm:.0f}  money_final={bm:.0f}")
    print(f"corr(phi_717, money_final) = "
          f"{torch.corrcoef(torch.stack([p, b]))[0,1]:.3f}")
    print(f"corr(phi_714, money_final) = "
          f"{torch.corrcoef(torch.stack([phi4.flatten(), b]))[0,1]:.3f}")
    print("\n quadrant (phi_717 vs money):   n    win-rate   <- watch hiPhi/loB")
    for pname, pmask in (("hi-phi", p >= pm), ("lo-phi", p < pm)):
        for bname, bmask in (("hi-B", b >= bm), ("lo-B", b < bm)):
            m = pmask & bmask
            n = int(m.sum())
            wr = float(w[m].float().mean()) if n else float("nan")
            flag = "  <== FAILURE ZONE" if (pname, bname) == ("hi-phi", "lo-B") \
                and n > 0.05 * p.numel() and wr < 0.35 else ""
            print(f"  {pname:7s} {bname:5s}: {n:5d}   {wr:.3f}{flag}")
    conv = (b / phi4.flatten().clamp(min=1)).clamp(max=2)
    print(f"\n conversion B/phi_714: p25={conv.kthvalue(int(0.25*conv.numel())).values:.2f} "
          f"p50={conv.median():.2f} p75={conv.kthvalue(int(0.75*conv.numel())).values:.2f}")
    print(f" winners' conversion p50: {conv[w].median():.2f}   "
          f"losers': {conv[~w].median():.2f}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 6))
        ax.scatter(p[w], b[w], s=6, alpha=0.5, label="winner")
        ax.scatter(p[~w], b[~w], s=6, alpha=0.5, label="loser")
        ax.set_xlabel("phi_717 (wealth at the bell, assets marked)")
        ax.set_ylabel("final money")
        ax.axvline(float(pm), lw=0.5); ax.axhline(float(bm), lw=0.5)
        ax.legend(); ax.set_title(Path(args.ckpt).name)
        png = out_dir / "phi_money_probe.png"
        fig.savefig(png, dpi=130, bbox_inches="tight")
        print(f"\n plot: {png}")
    except ImportError:
        print("\n (matplotlib unavailable — CSV written for local plotting)")
    print(f" csv: {csv}")
    print("PHI PROBE DONE")


if __name__ == "__main__":
    main()

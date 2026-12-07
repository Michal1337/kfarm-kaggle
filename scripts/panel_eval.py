"""THE SELECTOR: margin against a fixed rated panel, from diverse starts.

Candidates play each PANEL member (never each other); score = mean money
margin per opponent and pooled. Margin-vs-rated-panel is the only metric
that ever ranked agents in true ladder order (25/25 pairs, two bands).
Candidate-vs-candidate h2h is deliberately absent -- sibling pairs report
training regimes, not strength (measured three times).

Usage: panel_eval.py [--games N] [--ref-bank path --ref-frac f]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch

from kfarm.rl.config import TrainConfig
from kfarm.rl.ppo import load_state_filtered, resolve_device
from roundrobin import match, net_cls_for   # reuse the battle-tested loop

CANDIDATES = {
    "champ_1679":  "runs/h64_ref_frozen_v3.pt",
    "refonly_u3200": "runs/prodphi_refonly/checkpoint_latest.pt",
    "league_cur":  "runs/prodphi_league/checkpoint_latest.pt",
}
PANEL = {
    "forkA_908":   "runs/expV2streambc_h64/checkpoint_latest.pt",
    "lopromo_1186": "runs/lopromo_export.pt",
    "streambc_1085": "runs/streambc_export.pt",
    "v2champ_567": "runs/v2_champ_frozen.pt",
    "clone":       "runs/bc2_clone_100k_v3.pt",
    "lr3e5_1169":  "runs/prodphi_ladderref_lr3e5/checkpoint_latest.pt",
}


def load(path, cfg, device):
    net = net_cls_for(cfg)(cfg.model).to(device)
    ck = torch.load(path, map_location=device, weights_only=True)
    st = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    st = {(k[len("_orig_mod."):] if k.startswith("_orig_mod.") else k): v
          for k, v in st.items()}
    from kfarm.rl.net import assert_obs_v3
    assert_obs_v3(st, path)
    load_state_filtered(net, st, tag=Path(path).parent.name, verbose=False)
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return net


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=2048)
    ap.add_argument("--ref-bank", default=None)
    ap.add_argument("--ref-frac", type=float, default=0.0)
    ap.add_argument("--config", default="configs/prodphi_d0to11_lam1_h256_v3obs.yaml")
    args = ap.parse_args()
    cfg = TrainConfig.from_yaml(args.config)
    device = resolve_device(cfg.device)
    cands = {n: load(p, cfg, device) for n, p in CANDIDATES.items()}
    panel = {n: load(p, cfg, device) for n, p in PANEL.items()}
    print(f"{len(cands)} candidates x {len(panel)} panel, {args.games} games/pair, "
          f"bank={args.ref_bank} frac={args.ref_frac}\n", flush=True)
    print(f"{'candidate':<15} " + " ".join(f"{n[:11]:>11}" for n in panel)
          + f" {'POOLED MARGIN':>14}")
    for cn, cnet in cands.items():
        margins = []
        cells = []
        for pn, pnet in panel.items():
            wr, mc, mp = match(cnet, pnet, cfg, device, args.games, 321_000,
                               args.ref_bank, args.ref_frac)
            margins.append(mc - mp)
            cells.append(f"{mc - mp:>+11.0f}")
        print(f"{cn:<15} " + " ".join(cells)
              + f" {sum(margins)/len(margins):>+14.0f}", flush=True)


if __name__ == "__main__":
    main()

"""Does self-play narrowing explain 'better vs family, worse vs strangers'?

Hypothesis: mirror self-play visits a thin tube of states; later checkpoints
are sharper inside it and untrained outside it. Weak strangers are not weak
versions of us -- they drag the game OFF the tube, where a sharp policy acts
confidently wrong. Prediction: newer checkpoints lose MORE margin than the
champion when the opponent is weird, relative to their margin vs the
familiar argmax champion.

Opponent types (all from self-play material, no clones of other teams):
  champ_argmax   the familiar instrument (reference column)
  starter_bot    the scripted starter, every step (weak + weird)
  self_sampled   the candidate itself, actions SAMPLED not argmaxed
  clone_sampled  the BC clone sampled at tau=1 (weak, diffuse)
  eps30_bot      candidate argmax with 30% of steps replaced by the bot

Usage: narrowing_probe.py [games]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch

from kfarm.rl.config import TrainConfig
from kfarm.rl.net import KfarmNet2, assert_obs_v3
from kfarm.rl.ppo import load_state_filtered, resolve_device
from kfarm.rl.scripted_torch import torch_starter
from kfarm.rl.torch_env import TorchVecEnv

GAMES = int(sys.argv[1]) if len(sys.argv) > 1 else 1024
CFG = "configs/prodphi_d0to11_lam1_h256_v3obs.yaml"
CANDS = {
    "champ_1679":    "runs/h64_ref_frozen_v3.pt",
    "refonly_1250":  "runs/refonly_u3200_w.pt",
    "league_1180":   "runs/prodphi_league/checkpoint_latest.pt",
    "nosign_1131":   "runs/nosign_u2150_w.pt",
    "lr3e5_1144":    "runs/prodphi_ladderref_lr3e5/checkpoint_latest.pt",
}
CLONE = "runs/bc2_clone_100k_v3.pt"
OPP_TYPES = ["champ_argmax", "starter_bot", "self_sampled", "clone_sampled",
             "eps30_bot"]


def load(path, cfg, device):
    net = KfarmNet2(cfg.model).to(device)
    ck = torch.load(path, map_location=device, weights_only=True)
    st = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    st = {(k[len("_orig_mod."):] if k.startswith("_orig_mod.") else k): v
          for k, v in st.items()}
    load_state_filtered(net, assert_obs_v3(st, path), tag=Path(path).stem, verbose=False)
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return net


@torch.no_grad()
def play(cand, kind, champ, clone, cfg, device, seed):
    env = TorchVecEnv(GAMES, device=device, reward_mode="margin_econ", seed=seed,
                      obs_mode="v2", market_mode="static", compile_step=True)
    a_seat = torch.tensor([i % 2 for i in range(GAMES)], device=device)
    rows = 2 * GAMES
    row_a = torch.zeros(rows, dtype=torch.bool, device=device)
    row_a[2 * torch.arange(GAMES, device=device) + a_seat] = True
    row_o = ~row_a
    gen = torch.Generator(device=device).manual_seed(seed + 7)
    obs, masks = env.reset()
    wins = ties = n = 0
    ma = mo = 0.0
    while n < GAMES:
        oc = cand.act(obs, masks, deterministic=True)
        acts = {k: v.clone() for k, v in oc.actions.items()}

        def merge(src, mask):
            for k, v in acts.items():
                if k in src:
                    acts[k] = torch.where(mask.view(-1, *([1] * (v.dim() - 1))),
                                          src[k], v)

        if kind == "champ_argmax":
            merge(champ.act(obs, masks, deterministic=True).actions, row_o)
        elif kind == "starter_bot":
            merge(torch_starter(env), row_o)
        elif kind == "self_sampled":
            merge(cand.act(obs, masks, deterministic=False).actions, row_o)
        elif kind == "clone_sampled":
            merge(clone.act(obs, masks, deterministic=False).actions, row_o)
        elif kind == "eps30_bot":
            flip = torch.rand(rows, generator=gen, device=device) < 0.30
            merge(torch_starter(env), row_o & flip)
        obs, masks, _, _, infos = env.step(acts)
        if infos is not None:
            w, m = infos["winner"], infos["money"]
            n += w.shape[0]
            ties += int((w == -1).sum())
            wins += int((w == a_seat.to(w.device)).sum())
            sel = a_seat.to(m.device).view(-1, 1)
            ma += float(m.gather(1, sel).sum())
            mo += float(m.gather(1, 1 - sel).sum())
    n = max(n, 1)
    return (wins + 0.5 * ties) / n, ma / n, mo / n


def main():
    cfg = TrainConfig.from_yaml(CFG)
    device = resolve_device(cfg.device)
    champ = load(CANDS["champ_1679"], cfg, device)
    clone = load(CLONE, cfg, device)
    print(f"{GAMES} games per cell, day-0 starts, seats alternating\n", flush=True)
    print(f"{'candidate':<14} {'opponent':<14} {'win%':>6} {'cand$':>8} {'opp$':>8} {'margin':>8}")
    for cn, cp in CANDS.items():
        cand = champ if cn == "champ_1679" else load(cp, cfg, device)
        for kind in OPP_TYPES:
            wr, a, o = play(cand, kind, champ, clone, cfg, device, 4242)
            print(f"{cn:<14} {kind:<14} {100*wr:>6.1f} {a:>8.0f} {o:>8.0f} {a-o:>+8.0f}",
                  flush=True)
        print(flush=True)


if __name__ == "__main__":
    main()

"""Does opening-champion + midgame-arm beat the plain champion?

The fleet matrix decomposed cleanly: the champion owns the OPENING (85.5%
mean at day 0) and the new arms own the MIDGAME (they out-bank it 113-117k
to 76-78k from identical day 7-12 positions, winning ~99%). This plays the
composite: the champion runs its ladder-matching opening, then the arm takes
over -- NO forced purchases, and unlike the failed stack test the receiving
net has trained on exactly these hand-over boards (70% of its episodes start
on days 0-11).

Usage: handover_eval.py LATE_CKPT DAY [games]
Plays champ-throughout vs champ->late, seats alternating, deterministic.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch

from kfarm.rl.config import TrainConfig
from kfarm.rl.ppo import load_state_filtered, resolve_device
from kfarm.rl.torch_env import TorchVecEnv

LATE = sys.argv[1]
DAY = int(sys.argv[2])
GAMES = int(sys.argv[3]) if len(sys.argv) > 3 else 2048
CFG = "configs/prodphi_d0to11_lam1_h256_v3obs.yaml"
CHAMP = "runs/h64_ref_frozen_v3.pt"
HANDOVER = DAY * 24


def net_cls():
    from kfarm.rl.net import KfarmNet2
    return KfarmNet2


def load(path, cfg, device):
    net = net_cls()(cfg.model).to(device)
    ck = torch.load(path, map_location=device, weights_only=True)
    st = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    st = {(k[len("_orig_mod."):] if k.startswith("_orig_mod.") else k): v
          for k, v in st.items()}
    from kfarm.rl.net import assert_obs_v3
    load_state_filtered(net, assert_obs_v3(st, path), tag=Path(path).parent.name,
                        verbose=False)
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return net


@torch.no_grad()
def main():
    cfg = TrainConfig.from_yaml(CFG)
    device = resolve_device(cfg.device)
    champ = load(CHAMP, cfg, device)
    late = load(LATE, cfg, device)
    env = TorchVecEnv(GAMES, device=device, reward_mode="margin_econ", seed=888_000,
                      obs_mode="v2", market_mode="static", compile_step=True)
    a_seat = torch.tensor([i % 2 for i in range(GAMES)], device=device)
    rows = 2 * GAMES
    row_is_a = torch.zeros(rows, dtype=torch.bool, device=device)
    row_is_a[2 * torch.arange(GAMES, device=device) + a_seat] = True
    obs, masks = env.reset()
    wins = ties = n = 0
    ma = mb = 0.0
    t = 0
    while n < GAMES:
        oc = champ.act(obs, masks, deterministic=True)
        acts = {k: v.clone() for k, v in oc.actions.items()}
        if t >= HANDOVER:
            ol = late.act(obs, masks, deterministic=True)
            acts = {k: torch.where(row_is_a.view(-1, *([1] * (v.dim() - 1))),
                                   ol.actions[k], v) for k, v in acts.items()}
        obs, masks, _, _, infos = env.step(acts)
        t += 1
        if infos is not None:
            w, m = infos["winner"], infos["money"]
            n += w.shape[0]
            ties += int((w == -1).sum())
            wins += int((w == a_seat.to(w.device)).sum())
            sel = a_seat.to(m.device)
            ma += float(m.gather(1, sel.view(-1, 1)).sum())
            mb += float(m.gather(1, (1 - sel).view(-1, 1)).sum())
    wr = (wins + 0.5 * ties) / max(n, 1)
    print(f"handover day {DAY:>2}  late={Path(LATE).parent.name:<34} "
          f"stack win% {100*wr:5.1f}   stack money {ma/max(n,1):8.0f}   "
          f"champ money {mb/max(n,1):8.0f}", flush=True)


if __name__ == "__main__":
    main()

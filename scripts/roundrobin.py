"""Round-robin head-to-head between checkpoints, on the batched torch env.

Training-episode means are too noisy to separate close policies -- the three
forks of expV2streambc sit inside each other's swings for their whole lives.
This plays them against EACH OTHER instead, deterministically, thousands of
games at a time, which is the only comparison that actually decides anything.

Both seats alternate so seat bias cancels, and both sides play argmax, which
is what the ladder sees (deterministic deploy was worth ~220 rating on
identical weights).

Usage:
  roundrobin.py --ckpts A=runs/x/checkpoint_latest.pt B=runs/y/checkpoint_latest.pt
                --config configs/expV2streambc_h64.yaml --games 4096
"""

import argparse
import itertools
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kfarm.rl.config import TrainConfig
from kfarm.rl.ppo import load_state_filtered, resolve_device
from kfarm.rl.torch_env import TorchVecEnv


MARKET = "fast"


def net_cls_for(cfg):
    """KfarmNet2, from whichever tree this is running against.

    The local tree has it in kfarm.rl.net (model/joint/net2 were consolidated);
    the cluster still runs the pre-consolidation tree while the arms are live,
    where it is kfarm.rl.net2. Try both so one script drives either.
    """
    try:
        from kfarm.rl.net import KfarmNet2
    except ModuleNotFoundError:
        from kfarm.rl.net2 import KfarmNet2
    return KfarmNet2


def load(path, cfg, device):
    ck = torch.load(path, map_location=device, weights_only=True)
    st = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    st = {(k[len("_orig_mod."):] if k.startswith("_orig_mod.") else k): v
          for k, v in st.items()}
    # each side at ITS OWN architecture: from the checkpoint's model_cfg,
    # else the config.yaml next to it, else the shapes (n_heads assumed)
    from kfarm.rl.net import model_cfg_of
    mc = model_cfg_of(ck, st, cfg.model, path=path, tag=Path(path).parent.name)
    if (mc.embed_dim, mc.depth, mc.n_heads, mc.mlp_ratio, mc.head_hidden) != (
            cfg.model.embed_dim, cfg.model.depth, cfg.model.n_heads,
            cfg.model.mlp_ratio, cfg.model.head_hidden):
        print(f"  [{Path(path).parent.name}] arch: d={mc.embed_dim} "
              f"depth={mc.depth} heads={mc.n_heads} mlp={mc.mlp_ratio} "
              f"head_hidden={mc.head_hidden}")
    net = net_cls_for(cfg)(mc).to(device)
    # a pre-obs-v3 checkpoint must CRASH here, not load: load_state_filtered
    # drops a mismatched stem and re-initialises it, and the net then plays
    # lobotomised (the eval_ref bug, ref_wr 1.000 vs a 5k champion)
    from kfarm.rl.net import align_opp_sell, assert_obs_v3
    assert_obs_v3(st, path)
    # the env here always feeds reader channel 8, so a checkpoint that trained
    # before it existed gets that column neutralised: otherwise its random
    # init injects noise and the h2h scores a handicap rather than a policy.
    # Callers used to do this by hand with scripts/migrate_opp_sell.py.
    st = align_opp_sell(ck, st, True, tag=Path(path).parent.name)
    load_state_filtered(net, st, tag=Path(path).parent.name, verbose=False,
                        strict=True)
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return net


@torch.no_grad()
def match(a, b, cfg, device, games, seed0, bank=None, frac=0.0):
    """a vs b, seats alternating. -> (a_winrate, a_money, b_money).

    With `bank`, episodes start from real mid-game positions instead of the
    fixed opening -- the chess opening-book fix. From the fixed start both
    agents replay one narrow line and the later checkpoint wins by being
    further down it; the question is whether that survives diverse starts."""
    obs_mode = {"v2": "v2", "joint": "joint"}.get(
        getattr(cfg.model, "arch", ""), "rows")
    # An honest-clock bank (one carrying "day") needs per-env episode offsets,
    # so it requires stagger. Stagger also scatters envs across the season at
    # the FIRST reset by design, so those opening episodes are partial and are
    # skipped below.
    stag = bool(bank) and frac > 0
    # market "fast" and no compile (2026-09-11): both market modes are
    # engine-exact, but eager "static" pays the 16-round lockstep AND the
    # closed form on every index (~8x slower in eager), and compile_step
    # charges a warm-up that a few thousand games never amortise. A 4096-game
    # pair was taking ~14 minutes on an H100 with the old settings.
    env = TorchVecEnv(games, device=device, reward_mode="margin_econ", seed=seed0,
                      obs_mode=obs_mode, market_mode=MARKET,
                      compile_step=False, ref_state_bank=bank,
                      ref_state_frac=frac, stagger=stag)
    a_seat = torch.tensor([i % 2 for i in range(games)], device=device)
    row_is_a = torch.zeros(2 * games, dtype=torch.bool, device=device)
    row_is_a[2 * torch.arange(games, device=device) + a_seat] = True
    obs, masks = env.reset()
    wins = ties = n = 0
    ma = mb = 0.0
    first = torch.ones(games, dtype=torch.bool, device=device) if stag else None
    while n < games:
        oa = a.act(obs, masks, deterministic=True)
        ob = b.act(obs, masks, deterministic=True)
        acts = {k: torch.where(row_is_a.view(-1, *([1] * (v.dim() - 1))),
                               oa.actions[k], v)
                for k, v in ob.actions.items()}
        obs, masks, _, _, infos = env.step(acts)
        if infos is not None:
            # Under stagger only a subset of envs finishes per terminal step,
            # and infos are indexed by env_idx -- a_seat must be indexed the
            # same way or seats are attributed to the wrong games.
            idx = infos.get("env_idx")
            w, m = infos["winner"], infos["money"]
            seats = a_seat if idx is None else a_seat[idx]
            if first is not None and idx is not None:
                keep = ~first[idx]              # drop each env's partial opener
                first[idx] = False
                if not bool(keep.any()):
                    continue
                w, m, seats = w[keep], m[keep], seats[keep]
            n += w.shape[0]
            ties += int((w == -1).sum())
            wins += int((w == seats.to(w.device)).sum())
            sel = seats.to(m.device)
            ma += float(m.gather(1, sel.view(-1, 1)).sum())
            mb += float(m.gather(1, (1 - sel).view(-1, 1)).sum())
    return (wins + 0.5 * ties) / max(n, 1), ma / max(n, 1), mb / max(n, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True, help="NAME=path ...")
    ap.add_argument("--config", required=True)
    ap.add_argument("--games", type=int, default=4096)
    ap.add_argument("--seed0", type=int, default=555_000)
    ap.add_argument("--device", default=None)
    ap.add_argument("--ref-bank", default=None,
                    help="start-state bank; episodes begin mid-game")
    ap.add_argument("--ref-frac", type=float, default=0.0)
    ap.add_argument("--anchor", default="",
                    help="play only the pairs that include this checkpoint name; "
                         "the other pairs are assumed known (deterministic replays)")
    ap.add_argument("--market", default="fast", choices=("fast", "static"),
                    help="market resolver; training and the trainer's own eval use "
                         "static, this harness has used fast since 2026-09-11")
    args = ap.parse_args()
    global MARKET
    MARKET = args.market

    cfg = TrainConfig.from_yaml(args.config)
    device = resolve_device(args.device or cfg.device)
    named = [tuple(c.split("=", 1)) for c in args.ckpts]
    nets = {n: load(p, cfg, device) for n, p in named}
    print(f"{len(nets)} checkpoints, {args.games} games per pair, "
          f"deterministic, seats alternating\n", flush=True)

    names = [n for n, _ in named]
    score = {n: 0.0 for n in names}
    played = {n: 0 for n in names}
    print(f"{'pair':<28} {'A win%':>8} {'A money':>10} {'B money':>10}")
    if args.anchor:
        assert args.anchor in names, f"--anchor {args.anchor} is not one of {names}"
    for x, y in itertools.combinations(names, 2):
        if args.anchor and args.anchor not in (x, y):
            continue
        wr, mx, my = match(nets[x], nets[y], cfg, device, args.games,
                           args.seed0, args.ref_bank, args.ref_frac)
        print(f"{x + ' vs ' + y:<28} {wr * 100:8.1f} {mx:10.0f} {my:10.0f}",
              flush=True)
        score[x] += wr
        score[y] += 1 - wr
        played[x] += 1
        played[y] += 1

    print(f"\n{'checkpoint':<28} {'mean win% vs field':>20}")
    for n in sorted(names, key=lambda k: -score[k] / max(played[k], 1)):
        print(f"{n:<28} {100 * score[n] / max(played[n], 1):20.1f}")


if __name__ == "__main__":
    main()

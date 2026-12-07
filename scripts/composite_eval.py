"""Does a hand-over stack actually beat the champion alone?

Every head-to-head so far ran ONE policy for the whole game, and each agent
dominates the start distribution it trained on: the champion is 95.1% from
day 0 and 0.4% from day 11; lr3e5 is the reverse. None of that says whether
the STACK we would ship is better than what we already ship.

Three policies, full 30-day games from the real day-0 opening:

  champ      champion throughout                       (what we ship today)
  quad       champion throughout + FORCED third quad at day 11
  stack      champion to day 10 + forced quad + lr3e5 from day 11

The middle one is the control that matters. The champion holds ~13,965 coins
at the start of day 11 and the third quad costs 2,000 -- it can afford it seven
times over and never buys it. So `quad` isolates "the missing purchase" from
"the second network", and stack-vs-quad is the only comparison that prices the
hand-over itself.

Usage: composite_eval.py [games]
"""
import itertools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch

from kfarm.rl.config import TrainConfig
from kfarm.rl.ppo import load_state_filtered, resolve_device
from kfarm.rl.torch_env import TorchVecEnv

GAMES = int(sys.argv[1]) if len(sys.argv) > 1 else 2048
CFG = "configs/prodphi_ladderref.yaml"
CHAMP = "runs/h64_ref_frozen.pt"
LATE = "runs/prodphi_ladderref_lr3e5/checkpoint_latest.pt"
HANDOVER = 11 * 24          # first turn of day 11
LAND_STAGE_3RD = 2          # land head option k is legal iff quads == k


def net_cls():
    from kfarm.rl.net import KfarmNet2
    return KfarmNet2


def load(path, cfg, device):
    net = net_cls()(cfg.model).to(device)
    ck = torch.load(path, map_location=device, weights_only=True)
    st = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    st = {(k[len("_orig_mod."):] if k.startswith("_orig_mod.") else k): v
          for k, v in st.items()}
    load_state_filtered(net, st, tag=Path(path).parent.name, verbose=False)
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return net


@torch.no_grad()
def match(A, B, champ, late, cfg, device, games, seed0):
    """A, B are (use_late, force_quad) specs. -> (A winrate, A money, B money)."""
    env = TorchVecEnv(games, device=device, reward_mode="margin_econ", seed=seed0,
                      obs_mode="v2", market_mode="static", compile_step=True)
    a_seat = torch.tensor([i % 2 for i in range(games)], device=device)
    rows = 2 * games
    row_is_a = torch.zeros(rows, dtype=torch.bool, device=device)
    row_is_a[2 * torch.arange(games, device=device) + a_seat] = True
    obs, masks = env.reset()
    wins = ties = n = 0
    ma = mb = 0.0
    t = 0
    bought = torch.zeros(rows, dtype=torch.bool, device=device)
    while n < games:
        oc = champ.act(obs, masks, deterministic=True)
        acts = {k: v.clone() for k, v in oc.actions.items()}
        late_rows = ((row_is_a & A[0]) | (~row_is_a & B[0])) & (t >= HANDOVER)
        if bool(late_rows.any()):
            ol = late.act(obs, masks, deterministic=True)
            acts = {k: torch.where(late_rows.view(-1, *([1] * (v.dim() - 1))),
                                   ol.actions[k], v) for k, v in acts.items()}
        # Forced third quad. act() returns BOTH land_stage (the native head
        # choice) and land (the translated 0/1 count) -- and the ENV CONSUMES
        # `land`, because act() merges the translated keys over the native
        # ones. Writing land_stage alone is inert. Both are (rows, 1), so the
        # condition has to be viewed the same way or it broadcasts to
        # (rows, rows) instead of raising.
        if HANDOVER <= t < HANDOVER + 24:
            force = (row_is_a & A[1]) | (~row_is_a & B[1])
            legal = masks["land"].reshape(rows, -1)[:, LAND_STAGE_3RD].bool()
            want = (force & legal & (env.quads.reshape(-1) == 2)).view(-1, 1)
            if bool(want.any()):
                acts["land"] = torch.where(
                    want, torch.ones_like(acts["land"]), acts["land"])
                acts["land_stage"] = torch.where(
                    want, torch.full_like(acts["land_stage"], LAND_STAGE_3RD),
                    acts["land_stage"])
                bought[:] = bought | want.view(-1)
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
    q3 = float((env.quads.reshape(-1) >= 3).float().mean())
    print(f"    [forced-buy fired on {float(bought.float().mean())*100:.0f}% of rows; "
          f"{q3*100:.0f}% of seats ended with 3+ quads]", flush=True)
    return (wins + 0.5 * ties) / max(n, 1), ma / max(n, 1), mb / max(n, 1)


cfg = TrainConfig.from_yaml(CFG)
device = resolve_device(cfg.device)
champ, late = load(CHAMP, cfg, device), load(LATE, cfg, device)
SPECS = {"champ": (False, False), "quad": (False, True), "stack": (True, True)}
print(f"{GAMES} games per pair, deterministic, seats alternating, "
      f"hand-over at turn {HANDOVER} (day 11)\n")
print(f"{'pair':<26} {'A win%':>8} {'A money':>10} {'B money':>10}")
score = {k: 0.0 for k in SPECS}
for x, y in itertools.combinations(SPECS, 2):
    wr, mx, my = match(SPECS[x], SPECS[y], champ, late, cfg, device, GAMES, 777_000)
    print(f"{x + ' vs ' + y:<26} {wr*100:8.1f} {mx:10.0f} {my:10.0f}", flush=True)
    score[x] += wr
    score[y] += 1 - wr
print(f"\n{'policy':<26} {'mean win% vs field':>20}")
for k in sorted(score, key=lambda z: -score[z]):
    print(f"{k:<26} {100*score[k]/2:20.1f}")

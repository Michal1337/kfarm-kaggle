"""Where does our farm stop tracking the ladder's?

The day-7 snapshot said the champion matches the top quartile on land, labour
and herd -- but day 7 is one day BEFORE strong games start to diverge, and two
DAYS before the third quad appears. 99.3% of ladder seats finish on 3+ quads
(money by quads 2/3/4 = 61k/88k/95k) and ours pin at 2 forever, so the gap has
to open somewhere in this window.

Sweeps days 7-12 (the span the start-state bank covers) and prints our agent
against the ladder distribution at each. Both pooled over all 24 hours of the
day, because n_hands is zeroed at every midnight.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch

from kfarm.rl.config import TrainConfig
from kfarm.rl.net import KfarmNet2
from kfarm.rl.torch_env import TorchVecEnv, K_PLANT

CKPT = sys.argv[1] if len(sys.argv) > 1 else "runs/h64_export.pt"
BANK = sys.argv[2] if len(sys.argv) > 2 else "bc/states/ladder_states_v3.pt"
N = int(sys.argv[3]) if len(sys.argv) > 3 else 48
DAYS = range(7, 13)

cfg = TrainConfig.from_yaml("configs/prodphi_ladderref.yaml")
net = KfarmNet2(cfg.model)
ck = torch.load(CKPT, map_location="cpu", weights_only=True)
st = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
net.load_state_dict({(k[len("_orig_mod."):] if k.startswith("_orig_mod.") else k): v
                     for k, v in st.items()}, strict=False)
net.eval()

env = TorchVecEnv(N, device="cpu", obs_mode="v2", market_mode="fast",
                  compile_unit=False, compile_obs=False, compile_step=False,
                  seed=99, stagger=False)
obs, masks = env.reset()
snap = {d: [] for d in DAYS}
with torch.no_grad():
    for t in range(max(DAYS) * 24 + 24):
        out = net.act(obs, masks, deterministic=True)
        obs, masks, r, dn, i = env.step(out.actions)
        d = t // 24
        if d in snap:
            snap[d].append((env.money.clone(), env.quads.clone(),
                            env.n_hands.clone(), (env.animal > 0).sum(-1),
                            (env.kind == K_PLANT).sum(-1)))

b = torch.load(BANK, map_location="cpu")
FIELDS = ["money", "quads", "hands", "animals", "plants"]
print(f"{Path(CKPT).name}  vs  ladder top quartile, {N*2} farms x 24h per day\n")
print(f"{'day':>4}  {'':<8} {'OURS med':>9} {'LADDER med':>11} {'ladder IQR':>13}  gap")
for d in DAYS:
    cat = lambda j: torch.cat([s[j].reshape(-1).float() for s in snap[d]])
    ours = dict(zip(FIELDS, [cat(0), cat(1), cat(2), cat(3), cat(4)]))
    sel = b["day"].long() == d
    lad = dict(zip(FIELDS, [
        b["money"][sel].reshape(-1).float(), b["quads"][sel].reshape(-1).float(),
        b["n_hands"][sel].reshape(-1).float(),
        (b["animal"][sel] > 0).sum(-1).reshape(-1).float(),
        (b["kind"][sel] == K_PLANT).sum(-1).reshape(-1).float()]))
    for f in ("quads", "animals", "plants", "hands"):
        o, l = float(ours[f].quantile(.5)), float(lad[f].quantile(.5))
        lo, hi = float(lad[f].quantile(.25)), float(lad[f].quantile(.75))
        mark = "" if lo <= o <= hi else ("  <-- BEHIND" if o < lo else "  (above)")
        print(f"{d if f=='quads' else '':>4}  {f:<8} {o:>9.1f} {l:>11.1f} "
              f"{lo:>6.1f}-{hi:<6.1f}{mark}")
    print()

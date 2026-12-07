"""Does it actually BUY the third quad from a day-0 start?

The training console prints ep_quads with {:.0f}, so "quads=3" only means the
episode mean rounds to 3 -- and with ref_state_frac 0.7 on a days 7-12 bank,
~25% of training episodes START on a day-11/12 board that already has three
quads. So the logged mean can be inherited rather than bought.

This runs from the REAL day-0 opening, which is the only thing deploy ever
sees, and reports the full distribution plus the day each purchase lands.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch

from kfarm.rl.config import TrainConfig
from kfarm.rl.net import KfarmNet2
from kfarm.rl.torch_env import TorchVecEnv

CKPT = sys.argv[1] if len(sys.argv) > 1 else "pkg_lr3e5/weights.pt"
N = int(sys.argv[2]) if len(sys.argv) > 2 else 64
cfg = TrainConfig.from_yaml("configs/prodphi_ladderref.yaml")
net = KfarmNet2(cfg.model)
ck = torch.load(CKPT, map_location="cpu", weights_only=True)
st = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
net.load_state_dict({(k[len("_orig_mod."):] if k.startswith("_orig_mod.") else k): v
                     for k, v in st.items()}, strict=False)
net.eval()

env = TorchVecEnv(N, device="cpu", obs_mode="v2", market_mode="fast",
                  compile_unit=False, compile_obs=False, compile_step=False,
                  seed=41, stagger=False)
obs, masks = env.reset()
rows = 2 * N
buy_day = torch.full((rows,), -1, dtype=torch.long)   # day the 3rd quad lands
with torch.no_grad():
    for t in range(719):                              # stop BEFORE auto-reset
        out = net.act(obs, masks, deterministic=True)
        obs, masks, r, d, i = env.step(out.actions)
        q = env.quads.reshape(-1)
        newly = (q >= 3) & (buy_day < 0)
        buy_day[newly] = t // 24

q = env.quads.reshape(-1)
print(f"{CKPT}, {rows} seats, day-0 starts, read at turn 718 (pre-reset)\n")
for k in (1, 2, 3, 4):
    n = int((q == k).sum())
    if n:
        print(f"  {k} quads: {n:>4}/{rows}  ({100*n/rows:5.1f}%)")
got = buy_day[buy_day >= 0]
if got.numel():
    v = got.sort().values
    print(f"\n  reached 3 quads: {got.numel()}/{rows} ({100*got.numel()/rows:.1f}%)"
          f"   day bought: p25 {v[len(v)//4]}, median {v[len(v)//2]}, "
          f"p75 {v[3*len(v)//4]}")
else:
    print("\n  NEVER reaches 3 quads from a day-0 start")

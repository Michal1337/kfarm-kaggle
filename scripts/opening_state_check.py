"""Does the BC clone's day-7 farm land inside the top-of-ladder day-7 farms?

The opening agrees on the DESTINATION, not the route (opening_agreement.py:
~60% of strong games play the modal action at any turn, but only 3.7% follow
the same exact sequence through day 6). So an opening book has to be judged on
the STATE it reaches, not on replaying keystrokes -- and the cheapest coherent
opening we already own is the BC clone played deterministically.

This runs the clone from day 0 to the end of day 6 in mirror self-play and
compares its day-7 farm against the day-7 slice of the ladder start-state bank
(bc/states/ladder_states_v3.pt), which was hydrated from top-quartile games
through this same env. If the clone sits inside the ladder IQR it is a valid
opening; outside it, the script has to be fitted to the state instead.

Both sides pool the two seats. The bank keeps both players of each recorded
game, so the target is "a participant in a strong game", not "the winner".
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch

from kfarm.rl.config import TrainConfig
from kfarm.rl.net import KfarmNet2
from kfarm.rl.torch_env import TorchVecEnv, K_PLANT

CKPT = sys.argv[1] if len(sys.argv) > 1 else "runs/bc2_clone_100k.pt"
BANK = sys.argv[2] if len(sys.argv) > 2 else "bc/states/ladder_states_v3.pt"
N = int(sys.argv[3]) if len(sys.argv) > 3 else 64
DAY = int(sys.argv[4]) if len(sys.argv) > 4 else 7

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
# POOL THE WHOLE DAY. n_hands is zeroed at every midnight (_end_of_day), so
# reading at turn DAY*24 -- which IS a midnight -- reports 0 hands for any
# policy, however many it hires. The bank samples a random hour within the day
# (extract_ladder_states: t = day*24 + randrange(24)), so the comparison is
# only meaningful pooled over the same 24 hours.
obs, masks = env.reset()
snaps = []
with torch.no_grad():
    for t in range(DAY * 24 + 24):
        out = net.act(obs, masks, deterministic=True)
        obs, masks, r, d, i = env.step(out.actions)
        if t >= DAY * 24:
            snaps.append((env.money.clone(), env.quads.clone(),
                          env.n_hands.clone(), (env.animal > 0).sum(-1),
                          (env.kind == K_PLANT).sum(-1)))
cat = lambda j: torch.cat([s[j].reshape(-1).float() for s in snaps])


def stats(money, quads, hands, animals, plants):
    return {"money": money, "quads": quads, "hands": hands,
            "animals": animals, "plants": plants}


clone = stats(cat(0), cat(1), cat(2), cat(3), cat(4))

b = torch.load(BANK, map_location="cpu")
sel = b["day"].long() == DAY
print(f"clone: {N} envs x 2 seats x 24 hours = {len(snaps)*N*2} farm-snapshots in day {DAY}")
print(f"ladder: {int(sel.sum())} recorded games' day-{DAY} states "
      f"x 2 seats = {int(sel.sum())*2} farms\n")
lad = stats(b["money"][sel].reshape(-1).float(),
            b["quads"][sel].reshape(-1).float(),
            b["n_hands"][sel].reshape(-1).float(),
            (b["animal"][sel] > 0).sum(-1).reshape(-1).float(),
            (b["kind"][sel] == K_PLANT).sum(-1).reshape(-1).float())

q = lambda v, p: float(v.quantile(p))
print(f"{'':<9} {'CLONE':>21} | {'LADDER top quartile':>28}")
print(f"{'':<9} {'p25':>6} {'med':>7} {'p75':>7} | {'p25':>7} {'med':>8} {'p75':>8}  verdict")
for k in clone:
    c, l = clone[k], lad[k]
    cm, lo, hi = q(c, .5), q(l, .25), q(l, .75)
    inside = lo <= cm <= hi
    frac = float(((c >= lo) & (c <= hi)).float().mean())
    print(f"{k:<9} {q(c,.25):>6.0f} {cm:>7.0f} {q(c,.75):>7.0f} | "
          f"{lo:>7.0f} {q(l,.5):>8.0f} {hi:>8.0f}  "
          f"{'INSIDE' if inside else 'OUTSIDE':<7} IQR  ({100*frac:.0f}% of clone farms in range)")

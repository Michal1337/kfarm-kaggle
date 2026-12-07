"""Start-state bank from REAL TOP-OF-LADDER games, in the window where
strong players actually diverge.

The existing bank (bc/states/ref_states_v1.pt) is 21,600 positions from 360
games between five SCRIPTED bots, sampled from turn 60. Two problems: the
positions are the bots' mid-games, not the distribution we are rated against,
and turn 60 is day 2.5, where every strong game is still a near-copy of the
fixed opening.

Measured on 4,162 ladder episodes, top quartile by final money: the spread
across games (cv of total wealth) FALLS to 0.034 by day 5 -- the middle half
of all strong games sits within 200 coins of each other on livestock and every
one owns zero extra land -- then fans out from day 7 (livestock IQR 200 ->
1,400 as the herd/crop split is chosen) and again at day 11 (land IQR 2,000,
the only day where owning the third quad genuinely splits them).

So this samples days 7-12, weighted toward 7 and 11, from top-quartile games
only. Before day 6 there is nothing to sample: the positions are copies.

Ages are stored as (day - day0), not day0, because a loaded state begins a
fresh 720-turn episode at day 0 and the env re-derives day0 = -age.

Usage: extract_ladder_states.py bc/ladder out.pt [n_eps] [per_ep] [pct]
"""

import glob
import json
import random
import re
import sys
from pathlib import Path

ROOT = str(Path(__file__).resolve().parents[1])
sys.path.insert(0, ROOT)
sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch

from build_bc_dataset2 import hydrate_full
from kfarm.rl.torch_env import TorchVecEnv

EP_DIR = sys.argv[1] if len(sys.argv) > 1 else "bc/ladder"
OUT = sys.argv[2] if len(sys.argv) > 2 else "bc/states/ladder_states_v2.pt"
N_EPS = int(sys.argv[3]) if len(sys.argv) > 3 else 1500
PER_EP = int(sys.argv[4]) if len(sys.argv) > 4 else 8
PCT = float(sys.argv[5]) if len(sys.argv) > 5 else 0.75   # top quartile

# Which days to sample, as "day:weight,day:weight" in argv[6].
# Default is the original window (7 = herd/crop split, 11 = third quad).
# The day-11 bank uses "11:4,12:2,13:1": measured day by day, our champion
# tracks the top quartile EXACTLY through day 10 and then diverges at 11,
# where the ladder's third-quad IQR is 3.0-3.0 -- every strong game buys it,
# and we never have. One day later we are behind on animals AND plants too,
# because there is no space to put them.
DAY_WEIGHTS = {7: 3, 8: 2, 9: 2, 10: 2, 11: 3, 12: 2}
if len(sys.argv) > 6:
    DAY_WEIGHTS = {int(k): int(v) for k, v in
                   (kv.split(":") for kv in sys.argv[6].split(","))}
RE_R = re.compile(r'"rewards":\s*\[([0-9.eE+-]+),\s*([0-9.eE+-]+)\]')

FIELDS_G = ("kind", "crop", "animal", "yieldu", "consec", "bonus")
FIELDS_GB = ("tended", "cared", "fert_avail")


def final_money(path):
    try:
        with open(path, encoding="utf-8") as fh:
            m = RE_R.search(fh.read(65536))
        return (float(m.group(1)), float(m.group(2))) if m else None
    except Exception:
        return None


files = sorted(glob.glob(f"{EP_DIR}/**/*.json", recursive=True))
scored = []
for f in files:
    r = final_money(f)
    if r:
        scored.append((f, max(r)))
    if len(scored) >= N_EPS:
        break
if not scored:
    sys.exit(f"no episodes with a rewards header under {EP_DIR}")
cut = sorted(s for _, s in scored)[int(len(scored) * PCT)]
top = [f for f, s in scored if s >= cut]
print(f"{len(scored)} episodes scanned, keeping {len(top)} with final money "
      f">= {cut:.0f} (top {100 * (1 - PCT):.0f}%)", flush=True)

env = TorchVecEnv(1, device="cpu", obs_mode="v2", market_mode="fast",
                  compile_unit=False, compile_obs=False, compile_step=False)
env.reset()

acc = {k: [] for k in ("money", "quads", "n_hands", "hires_today", "pos",
                       "shed", "seeds", "uinv", "minv", "shops", "age",
                       "fert_left", "lifespan_left", "day",
                       *FIELDS_G, *FIELDS_GB)}
pool = [d for d, w in DAY_WEIGHTS.items() for _ in range(w)]
rng = random.Random(1234)
kept = 0
for n, path in enumerate(top):
    try:
        steps = json.load(open(path, encoding="utf-8"))["steps"]
    except Exception:
        continue
    for day in rng.sample(pool, min(PER_EP, len(pool))):
        t = day * 24 + rng.randrange(24)          # any turn of that day
        if t >= len(steps) - 1:
            continue
        try:
            hydrate_full(env, steps[t][0]["observation"],
                         steps[t][1]["observation"], t)
        except Exception:
            continue
        d = int(env._day_t.view(-1)[0])
        acc["money"].append(env.money[0].clone().float())
        acc["quads"].append(env.quads[0].clone().short())
        acc["n_hands"].append(env.n_hands[0].clone().short())
        acc["hires_today"].append(env.hires_today[0].clone().short())
        acc["pos"].append(env.pos[0].clone().short())
        acc["shed"].append(env.shed[0].clone().short())
        acc["seeds"].append(env.seeds[0].clone().int())
        acc["uinv"].append(env.uinv[0].clone().short())
        acc["minv"].append(env.minv[0].clone().int())
        acc["shops"].append(env.shops[0].clone().short())
        for k in FIELDS_G:
            acc[k].append(getattr(env, k)[0].clone().short())
        for k in FIELDS_GB:
            acc[k].append(getattr(env, k)[0].clone())
        acc["age"].append((d - env.day0[0]).clamp(-32000, 32000).short())
        fl = torch.where(env.fert_until[0] >= 0, env.fert_until[0] - d,
                         torch.full_like(env.fert_until[0], -1))
        acc["fert_left"].append(fl.short())
        # THE CLOCK. Storing the day is what lets a loaded position keep the
        # days it really had left instead of being handed a fresh 30-day
        # season; the env shifts its episode offset by this many days. Whole
        # days only -- the hour is global to all envs -- so the within-day
        # hour of the recording is not preserved.
        acc["day"].append(torch.tensor(d, dtype=torch.short))
        # lifespan is an absolute STEP of death, so it is meaningless outside
        # the recording's own clock -- store what is LEFT and let the loader
        # re-base it (the old raw copy was wrong by the recording's turn).
        ls = env.lifespan[0]
        acc["lifespan_left"].append(
            torch.where(ls >= 0, (ls - t).clamp(min=0),
                        torch.full_like(ls, -1)).short())
        kept += 1
    if (n + 1) % 100 == 0:
        print(f"  {n + 1}/{len(top)} episodes, {kept} states", flush=True)

bank = {k: torch.stack(v) for k, v in acc.items() if v}
Path(OUT).parent.mkdir(parents=True, exist_ok=True)
torch.save(bank, OUT)
mb = sum(t.numel() * t.element_size() for t in bank.values()) / 1e6
print(f"WROTE {OUT}: {kept} states, {mb:.1f} MB")

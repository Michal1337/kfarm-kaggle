"""Recorded reference games -> a compact tensor bank of START STATES.

The episode pickles need kaggle_environments to unpickle and total 6.4 GB, so
they cannot be touched at training time. This runs ONCE (venv-eval, CPU) and
writes a single .pt the trainer loads into memory: every field TorchVecEnv
needs to reconstruct a farm, for many sampled mid-game positions.

Plant/animal ages are stored as AGE (day - day0), not day0, because the
loaded state starts a FRESH 720-turn episode at day 0 — the env re-derives
day0 = -age so a half-grown crop stays half-grown.

Usage: extract_ref_states.py <episode_dir> <out.pt> [n_episodes] [per_episode]
"""
import glob
import pickle
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch

from kfarm.rl.torch_env import TorchVecEnv
from build_bc_dataset import _to_plain, hydrate_full

EP_DIR = sys.argv[1]
OUT = sys.argv[2]
N_EPS = int(sys.argv[3]) if len(sys.argv) > 3 else 120
PER_EP = int(sys.argv[4]) if len(sys.argv) > 4 else 40
# skip the opening (nothing built yet) and the final liquidation turns
LO, HI = 60, 690

env = TorchVecEnv(1, device="cpu", reward_mode="margin_econ", obs_mode="joint",
                  market_mode="fast", compile_unit=False, compile_obs=False,
                  compile_step=False)
env.reset()

FIELDS_G = ("kind", "crop", "animal", "yieldu", "consec", "bonus")
FIELDS_GB = ("tended", "cared", "fert_avail")
acc = {k: [] for k in ("money", "quads", "n_hands", "hires_today", "pos",
                       "shed", "seeds", "uinv", "minv", "shops", "age",
                       "fert_left", "lifespan", *FIELDS_G, *FIELDS_GB)}

files = sorted(glob.glob(str(Path(EP_DIR) / "*.pkl")))[:N_EPS]
rng = random.Random(1234)
kept = 0
for n, path in enumerate(files):
    try:
        steps = pickle.load(open(path, "rb"))["steps"]
    except Exception as exc:
        print(f"  skip {Path(path).stem}: {exc}", flush=True)
        continue
    hi = min(HI, len(steps) - 2)
    if hi <= LO:
        continue
    for t in sorted(rng.sample(range(LO, hi), min(PER_EP, hi - LO))):
        try:
            o0 = _to_plain(steps[t][0]["obs"])
            o1 = _to_plain(steps[t][1]["obs"])
            hydrate_full(env, o0, o1, t)
        except Exception:
            continue
        day = int(env._day_t.view(-1)[0])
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
        # store ages/remaining, not absolute days (see module docstring)
        acc["age"].append((day - env.day0[0]).clamp(-32000, 32000).short())
        fl = torch.where(env.fert_until[0] >= 0, env.fert_until[0] - day,
                         torch.full_like(env.fert_until[0], -1))
        acc["fert_left"].append(fl.short())
        acc["lifespan"].append(env.lifespan[0].clone().short())
        kept += 1
    if (n + 1) % 10 == 0:
        print(f"  {n + 1}/{len(files)} episodes, {kept} states", flush=True)

bank = {k: torch.stack(v) for k, v in acc.items() if v}
torch.save(bank, OUT)
mb = sum(t.numel() * t.element_size() for t in bank.values()) / 1e6
print(f"WROTE {OUT}: {kept} states, {mb:.1f} MB")
print("fields:", {k: tuple(v.shape) for k, v in list(bank.items())[:5]})

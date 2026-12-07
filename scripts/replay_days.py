"""Per-day farm state of both seats in recorded ladder games: quads, animals
on tiles, crops, cash. Usage: replay_days.py EP.json [EP.json ...] --team NAME"""
import json
import sys
from pathlib import Path

ROOT = str(Path(__file__).resolve().parents[1])
sys.path.insert(0, ROOT)
sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch

from build_bc_dataset2 import hydrate_full
from kfarm.rl.torch_env import TorchVecEnv, K_PLANT

args = [a for a in sys.argv[1:] if not a.startswith("--")]
team = sys.argv[sys.argv.index("--team") + 1]
paths = [a for a in args if a.endswith(".json")]
env = TorchVecEnv(1, device="cpu", obs_mode="v2", market_mode="fast",
                  compile_unit=False, compile_obs=False, compile_step=False)
env.reset()
acc = {}
for p in paths:
    d = json.load(open(p, encoding="utf-8"))
    names = [a.get("Name") for a in d["info"]["Agents"]]
    if team not in names:
        continue
    t_idx = names.index(team)
    steps = d["steps"]
    for day in range(30):
        t = min(day * 24 + 12, len(steps) - 2)
        hydrate_full(env, steps[t][0]["observation"], steps[t][1]["observation"], t)
        for seat, who in ((t_idx, "team"), (1 - t_idx, "opp")):
            r = acc.setdefault((who, day), [0, 0.0, 0.0, 0.0, 0.0])
            r[0] += 1
            r[1] += float(env.quads[0, seat])
            r[2] += float((env.animal[0, seat] > 0).sum())
            r[3] += float((env.kind[0, seat] == K_PLANT).sum())
            r[4] += float(env.money[0, seat])
    print("  %s: %s vs %s, rewards %s" % (Path(p).name, names[t_idx], names[1 - t_idx], d.get("rewards")), flush=True)
print("\nper day (hour 12), mean over games: %s | opponent" % team)
print("day   quads animals  crops    cash |  quads animals  crops    cash")
for day in range(30):
    a, b = acc.get(("team", day)), acc.get(("opp", day))
    if not a:
        continue
    fa = [x / a[0] for x in a[1:]]
    fb = [x / b[0] for x in b[1:]]
    print("%3d  %5.2f %7.2f %6.2f %7.0f | %5.2f %7.2f %6.2f %7.0f" % (day, *fa, *fb))
print("REPLAY DAYS DONE")

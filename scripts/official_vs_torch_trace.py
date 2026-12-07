"""Same matchup (v3ref policy vs starter), official engine vs torch env:
per-day milk price, unlocked shops, our money, our herd size.

The 2x gap (75k torch / 39k official) must live in DYNAMICS the torch env
generates internally (shop unlocks, weeds) or starter fidelity -- everything
else (market math, masks, hydration, hidden info) has been ruled out.
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 2000

# ---------- part A: official engine ----------
print("=== OFFICIAL ENGINE: pkg_v3ref/main.py vs starter, seed %d ===" % SEED)
os.chdir(str(ROOT / "pkg_v3ref"))
sys.path.insert(0, str(ROOT / "pkg_v3ref"))
from kaggle_environments import make
env = make("kaggriculture", configuration={"seed": SEED})
env.run(["main.py", "starter"])
os.chdir(str(ROOT))
steps = env.steps
print("day | milk wool  egg wheat | shops | money0 | animals0")
for t in range(23, len(steps), 24):
    o = steps[t][0]["observation"]
    pr = o["market"]["prices"]
    shops = o["town"]["unlocked_shops"]
    farm = o["farms"][0]
    an = sum(1 for row in farm["tiles"] for tl in row
             if isinstance(tl, dict) and "animal" in tl)
    print("%3d | %4d %4d %4d %5d | %5d | %6.0f | %d  %s"
          % (t // 24, pr["MILK"], pr["WOOL"], pr["EGG"], pr["WHEAT"],
             len(shops), farm["money"], an,
             sorted(s[:6] for s in shops) if t // 24 in (5, 15, 29) else ""))
print("final rewards:", steps[-1][0]["reward"], steps[-1][1]["reward"])

# ---------- part B: torch env ----------
print()
print("=== TORCH ENV (fast market, internal events): same policy vs torch_starter ===")
import torch
from kfarm.rl.config import TrainConfig, EnvConfig, PPOTrainConfig
from kfarm.rl.net import ModelConfig
from kfarm.rl.ppo import PPOTrainer
from kfarm.rl.torch_env import TorchVecEnv
from kfarm.rl.scripted_torch import torch_starter
from kfarm.constants import PRODUCTS

MILK, WOOL, EGG, WHEAT = (PRODUCTS.index(x) for x in ("MILK", "WOOL", "EGG", "WHEAT"))
cfg = TrainConfig(
    run_name="_trace", device="cpu",
    env=EnvConfig(backend="torch", n_envs=4, reward_mode="margin_econ",
                  margin_econ_symlog=True, margin_econ_pot="sqrt",
                  econ_melt_turns=720, value_land=True, phi_liquid=True,
                  seed0=SEED, stagger=False, compile_unit=False,
                  compile_obs=False, compile_step=False),
    model=ModelConfig(arch="joint", embed_dim=128, depth=4, n_heads=8,
                      aux_margin=False),
    ppo=PPOTrainConfig(total_updates=1, horizon=64, minibatch_size=8192,
                       bf16=False, compile=False, collect_graphs=False,
                       eval_every=10**9, checkpoint_every=10**9, snapshot_every=0))
tr = PPOTrainer(cfg)
tr.load_checkpoint("runs/expF1_v3ref/v3ref_74k_frozen.pt")
tr.model.eval()
env = TorchVecEnv(4, device="cpu", reward_mode="margin_econ", seed=SEED,
                  obs_mode="joint", market_mode="fast")
obs, masks = env.reset()
rows = 2 * env.N
row_is_pol = torch.tensor([r % 2 == 0 for r in range(rows)])  # seat 0 = policy
print("day | milk wool  egg wheat | shops | money0 | animals0")
with torch.no_grad():
    for t in range(719):
        out = tr.model.act(obs, masks)
        bot = torch_starter(env)
        actions = {k: torch.where(row_is_pol.view(-1, *([1] * (v.dim() - 1))),
                                  out.actions[k], v) for k, v in bot.items()}
        obs, masks, _, dones, infos = env.step(actions)
        if t % 24 == 23:
            pr = env.prices()[0]
            an = int((env.animal[0, 0] > 0).sum())
            print("%3d | %4d %4d %4d %5d | %5d | %6.0f | %d"
                  % (t // 24, pr[MILK], pr[WOOL], pr[EGG], pr[WHEAT],
                     int(env.shops[0].sum()), env.money[0, 0].item(), an))
        if bool(dones.any()):
            break
print("final money:", env.money[0].tolist())

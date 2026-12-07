"""What does the second agent COST the economy?

Runs a checkpoint in two conditions on the same seeds and compares seat 0:
  mirror : both seats play the policy (training condition)
  solo   : seat 1 does nothing (all-PASS) -> no price competition, no
           opponent-induced price noise in seat 0's credit

Difference = the price-competition tax on the economy under mirror self-play.

Usage: solo_probe.py <checkpoint> <tag> [n_envs]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch

from kfarm.rl.config import TrainConfig, EnvConfig, PPOTrainConfig
from kfarm.rl.net import ModelConfig
from kfarm.rl.ppo import PPOTrainer

CKPT = sys.argv[1]
TAG = sys.argv[2] if len(sys.argv) > 2 else "probe"
N = int(sys.argv[3]) if len(sys.argv) > 3 else 256
T = 719


def build():
    cfg = TrainConfig(
        run_name="_soloprobe", device="auto",
        env=EnvConfig(backend="torch", n_envs=N, reward_mode="margin_econ",
                      seed0=1234, stagger=False,
                      market_mode="fast", compile_unit=False, compile_obs=False,
                      compile_step=False, env_graphs=False),
        model=ModelConfig(arch="joint", embed_dim=128, depth=4, n_heads=8),
        ppo=PPOTrainConfig(total_updates=1, horizon=64, minibatch_size=8192,
                           bf16=False, compile=False, collect_graphs=False,
                           eval_every=10**9, checkpoint_every=10**9,
                           snapshot_every=0),
    )
    tr = PPOTrainer(cfg)
    tr.load_checkpoint(CKPT)
    tr.model.eval()
    return tr


def rollout(tr, solo):
    """seat 0 always plays the policy; seat 1 plays PASS when solo=True.
    Rows are 2*env + seat, so seat 1 is the odd rows."""
    env = tr.env
    obs, masks = env.reset()
    with torch.no_grad():
        for t in range(T):
            out = tr.model.act(obs, masks)
            a = out.actions
            if solo:
                a = {k: v.clone() for k, v in a.items()}
                for k in a:
                    a[k][1::2] = 0            # seat 1 -> all-PASS
            w = env._phi_raw().double()
            obs, masks, rew, dones, infos = env.step(a)
            if bool(dones.any()):
                return (infos["money"].float().cpu(), w.float().cpu(),
                        infos["sell_revenue"].float().cpu(),
                        infos["harvested"].float().cpu(),
                        infos["plants"].float().cpu())


print(f"===== SOLO PROBE [{TAG}] ckpt={CKPT} N={N} =====")
rows = {}
for solo in (False, True):
    tr = build()                                   # fresh env/seeds each time
    money, wealth, srev, harv, plants = rollout(tr, solo)
    rows["solo" if solo else "mirror"] = dict(
        money=float(money[:, 0].mean()), wealth=float(wealth[:, 0].mean()),
        srev=float(srev[:, 0].mean()), harv=float(harv[:, 0].mean()),
        plants=float(plants[:, 0].mean()),
        wealth_p90=float(wealth[:, 0].kthvalue(int(0.9 * N)).values))

m, s = rows["mirror"], rows["solo"]
print(f"{'metric':>12} {'mirror':>12} {'solo':>12} {'solo/mirror':>12}")
for k in ("wealth", "wealth_p90", "money", "srev", "harv", "plants"):
    r = s[k] / m[k] if m[k] else float("nan")
    print(f"{k:>12} {m[k]:>12.0f} {s[k]:>12.0f} {r:>11.2f}x")
tax = 1.0 - (s["wealth"] and m["wealth"] / s["wealth"])
print(f"\nprice-competition tax on wealth: {100 * tax:.1f}% "
      f"(what the opponent costs seat 0)")
print("SOLO PROBE DONE")

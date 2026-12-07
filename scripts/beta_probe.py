"""Empirical beta probe: measure the absolute own-potential stream against the
gap + terminal streams on real rollouts, for a grid of beta values.

Usage: beta_probe.py <checkpoint> <econ_melt_turns> <tag>

Answers, per checkpoint:
  1. dense-scale ratio: per-step |own delta| vs |gap delta|
  2. objective share: beta*|own_sum| vs |gap_sum| + terminal, per episode
  3. win-dominance: fraction of realistic outcome pairs where lose-but-rich
     out-scores win-but-poor (must stay ~0 or beta is too high)
  4. crash defense: beta * ownpot(summit -> 0) vs episode-return noise std
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch

from kfarm.rl.config import TrainConfig, EnvConfig, PPOTrainConfig
from kfarm.rl.net import ModelConfig
from kfarm.rl.ppo import PPOTrainer

CKPT, MELT, TAG = sys.argv[1], int(sys.argv[2]), sys.argv[3]
N = 1024
BETAS = (0.1, 0.25, 0.5, 1.0)

cfg = TrainConfig(
    run_name="_betaprobe", device="auto",
    env=EnvConfig(backend="torch", n_envs=N, reward_mode="margin_econ",
                  margin_econ_symlog=True, econ_melt_turns=MELT,
                  seed0=77, stagger=False),
    model=ModelConfig(arch="joint", embed_dim=128, depth=4, n_heads=8),
    ppo=PPOTrainConfig(total_updates=1, horizon=64, minibatch_size=8192,
                       bf16=True, compile=False, collect_graphs=False,
                       eval_every=10**9, checkpoint_every=10**9, snapshot_every=0),
)
tr = PPOTrainer(cfg)
tr.load_checkpoint(CKPT)
env = tr.env
obs, masks = env.reset()

gap_dense = torch.zeros(719, N, 2, device=tr.device)
own_dense = torch.zeros(719, N, 2, device=tr.device)
own_prev = torch.zeros(N, 2, dtype=torch.float64, device=tr.device)
tr.model.eval()
with torch.no_grad():
    for t in range(719):
        with tr._autocast():
            out = tr.model.act(obs, masks)
        obs, masks, rew, dones, infos = env.step(out.actions)
        gap_dense[t] = rew.view(N, 2)          # beta=0: pure gap terms (+sign at end)
        done = bool(dones.any())
        phi = env.money.double() if done else env._phi().double()
        opot = env._gap_pot((phi - 3000.0) / 1000.0)
        own_dense[t] = (opot - own_prev).float()
        own_prev.copy_(opot)
        if done:
            money = infos["money"].float()

gap_dense = gap_dense.cpu(); own_dense = own_dense.cpu(); money = money.cpu()
m0, m1 = money[:, 0], money[:, 1]
margin = m0 - m1
sign0 = torch.sign(margin)

def symlog(x):
    return torch.sign(x) * torch.log1p(x.abs())

# per-episode analytic sums (telescoped)
gap_sum0 = symlog(margin / 1000.0)                       # seat0 gap total (ex-sign)
own_sum = symlog((money - 3000.0) / 1000.0)              # [N,2] own totals

print(f"===== BETA PROBE [{TAG}] ckpt={CKPT} melt={MELT} N={N} =====")
print(f"money: seat0 mean={m0.mean():.0f} seat1 mean={m1.mean():.0f} "
      f"max={money.max():.0f}  |margin| p50={margin.abs().median():.0f}")

ga = gap_dense[:718].abs(); oa = own_dense[:718].abs()
print("--- dense per-step (t<718) ---")
print(f"  |gap delta|: mean={ga.mean():.5f} p99="
      f"{ga.flatten().kthvalue(int(0.99 * ga.numel())).values:.5f}")
print(f"  |own delta|: mean={oa.mean():.5f} p99="
      f"{oa.flatten().kthvalue(int(0.99 * oa.numel())).values:.5f}")
print(f"  own/gap dense scale ratio: {float(oa.mean() / (ga.mean() + 1e-9)):.2f}")

# episode return noise (seat0): gap total + sign, std across envs
ret0 = gap_sum0 + sign0
noise = ret0.std()
print(f"--- episode return (beta=0, seat0): mean={ret0.mean():+.3f} "
      f"std={noise:.3f} ---")

# realistic outcome pools for dominance check
win_pool, lose_pool = [], []
for s in range(2):
    sgn = sign0 if s == 0 else -sign0
    w = sgn > 0
    mm = margin.abs() / 1000.0
    win_pool.append(torch.stack([symlog(mm[w]), own_sum[w, s]], 1))
    lose_pool.append(torch.stack([-symlog(mm[~w]), own_sum[~w, s]], 1))
wins = torch.cat(win_pool); loses = torch.cat(lose_pool)

crash_drop = float(symlog(torch.tensor(14.0)) - symlog(torch.tensor(-3.0)))
print(f"--- per-beta (crash ride 17k->0 costs beta*{crash_drop:.2f}) ---")
for b in BETAS:
    share = (b * own_sum.abs() /
             (b * own_sum.abs() + gap_sum0.abs().unsqueeze(1) + 1.0)).mean()
    # dominance: all (win, lose) cross pairs; violation if lose-rich beats win-poor
    tw = 1.0 + wins[:, 0] + b * wins[:, 1]                 # [W]
    tl = -1.0 + loses[:, 0] + b * loses[:, 1]              # [L] (gap term <0)
    viol = (tl.unsqueeze(0) > tw.unsqueeze(1)).float().mean()
    snr = b * crash_drop / float(noise + 1e-9)
    print(f"  beta={b:<4} obj-share={share:.1%}  dominance-viol={viol:.2%}  "
          f"crash-SNR={snr:.2f}  own-term ep-mean={b * own_sum.mean():+.3f}")
print("BETA PROBE DONE")

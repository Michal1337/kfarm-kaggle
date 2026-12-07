"""Why do we plateau? Measure the two F1 reward streams against each other
on real rollouts of a checkpoint sitting AT the plateau.

Claim under test: at altitude the own-wealth term's gradient is negligible
next to the gap term's, and the gap term is zero-mean under mirror play —
so growth is buried under competition noise and the economy stops moving.

Reports, per checkpoint:
  1. per-step scale: mean |d gap| vs mean |beta*d own|, ratio
  2. per-episode: own total (the growth signal, consistent) vs gap total
     std across games (the competition noise floor) -> SNR
  3. analytic marginal reward per COIN at the observed operating point,
     for both terms — the gradient the policy actually follows

Usage: grad_probe.py <checkpoint> <tag> [n_envs]
Geometry is F1's: melt 720, pot sqrt, own_src wealth (unmelted), beta 0.25.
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
N = int(sys.argv[3]) if len(sys.argv) > 3 else 512
BETA = 0.25
T = 719

cfg = TrainConfig(
    run_name="_gradprobe", device="auto",
    env=EnvConfig(backend="torch", n_envs=N, reward_mode="margin_econ",
                  econ_melt_turns=720, margin_econ_symlog=True,
                  margin_econ_pot="sqrt", margin_econ_own_src="wealth",
                  margin_econ_beta=0.0,          # env pays gap ONLY
                  margin_econ_gap_coef=1.0,
                  # env compile OFF: inductor miscompiles the fused step on
                  # CPU (UnboundLocalError in generated code)
                  market_mode="fast", compile_unit=False, compile_obs=False,
                  compile_step=False, env_graphs=False,
                  seed0=77, stagger=False),
    model=ModelConfig(arch="joint", embed_dim=128, depth=4, n_heads=8),
    ppo=PPOTrainConfig(total_updates=1, horizon=64, minibatch_size=8192,
                       bf16=False, compile=False, collect_graphs=False,
                       eval_every=10**9, checkpoint_every=10**9,
                       snapshot_every=0),
)
tr = PPOTrainer(cfg)
tr.load_checkpoint(CKPT)
env = tr.env
obs, masks = env.reset()
start = float(env.starting_money)
pot_fn = getattr(env, "_own_pot_fn", None) or env._gap_pot

gap_d = torch.zeros(T, N, 2)
own_d = torch.zeros(T, N, 2)
prev = None
money = None
tr.model.eval()
with torch.no_grad():
    for t in range(T):
        w = env._phi_raw().double()                     # money + assets, full value
        opot = pot_fn(((w - start) / 1000.0).to(torch.float32))
        if prev is not None:
            own_d[t - 1] = (BETA * (opot - prev)).cpu()
        prev = opot
        with tr._autocast():
            out = tr.model.act(obs, masks)
        obs, masks, rew, dones, infos = env.step(out.actions)
        gap_d[t] = rew.view(N, 2).float().cpu()
        if bool(dones.any()):
            money = infos["money"].float().cpu()
            wealth_end = w.float().cpu()                 # pre-terminal wealth

m0, m1 = money[:, 0], money[:, 1]
margin = (m0 - m1).abs()
ga = gap_d[:T - 1].abs()
oa = own_d[:T - 1].abs()

print(f"===== GRAD PROBE [{TAG}] ckpt={CKPT} N={N} beta={BETA} =====")
print(f"operating point: money p50={m0.median():.0f} "
      f"wealth p50={wealth_end.median():.0f} |margin| p50={margin.median():.0f}")
print("--- per-step stream scale (t<718) ---")
print(f"  mean |d gap|      = {ga.mean():.6f}")
print(f"  mean |beta*d own| = {oa.mean():.6f}")
print(f"  gap / own ratio   = {float(ga.mean() / (oa.mean() + 1e-12)):.1f}x")

# telescoped episode totals
sq = lambda x: torch.sign(x) * torch.sqrt(x.abs())
own_tot = BETA * sq((wealth_end - start) / 1000.0)        # [N,2] growth signal
gap_tot = sq((m0 - m1) / 1000.0)                          # [N] seat0 gap total
print("--- per-episode signal vs noise ---")
print(f"  own total (growth, seat mean) = {own_tot.mean():+.3f} "
      f"(std {own_tot.std():.3f})")
print(f"  gap total (competition)       = {gap_tot.mean():+.3f} "
      f"(std {gap_tot.std():.3f})  <- zero-mean under mirror play")
print(f"  sign term                     = +-1.000")
print(f"  SNR growth/competition-noise  = "
      f"{float(own_tot.mean().abs() / (gap_tot.std() + 1e-9)):.3f}")

# analytic marginal reward per coin at the operating point
w50 = float((wealth_end.median() - start) / 1000.0)
g50 = float(margin.median() / 1000.0)
d_own = BETA / (2000.0 * max(w50, 1e-6) ** 0.5)
d_gap = 1.0 / (2000.0 * max(g50, 1e-6) ** 0.5)
print("--- marginal reward per COIN at the operating point ---")
print(f"  d(own)/dcoin at wealth {w50 * 1000 + start:.0f} = {d_own:.3e}")
print(f"  d(gap)/dcoin at margin {g50 * 1000:.0f} = {d_gap:.3e}")
print(f"  competition is {float(d_gap / (d_own + 1e-15)):.1f}x steeper than growth")
print("GRAD PROBE DONE")

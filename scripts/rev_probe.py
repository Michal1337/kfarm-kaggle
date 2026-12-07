"""Revenue-beta probe: size beta and pick own-pot compression for the
cumulative-revenue term, at BOTH ends of training.

Rolls out (a) a random-init policy (bootstrap end) and (b) the champion
checkpoint (mature end). For each, measures per-step gap-term and rev-term
streams, then scores {beta} x {sqrt, log} on:
  - objective share of the rev term (want HIGH at bootstrap for ignition,
    LOW at maturity so competition dominates)
  - win-dominance violations at maturity (rev-rich loser beating poor winner)
  - bootstrap signal: mean |beta * d(pot(rev))| per step vs gap-stream noise
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch

from kfarm.rl.config import TrainConfig, EnvConfig, PPOTrainConfig
from kfarm.rl.net import ModelConfig
from kfarm.rl.ppo import PPOTrainer

CKPT = sys.argv[1]                      # champion checkpoint
CKPT2 = sys.argv[2] if len(sys.argv) > 2 else None   # e.g. S10's rev-trained latest
N = 1024
BETAS = (0.1, 0.25, 0.5, 1.0)

def sqrtpot(x):
    return torch.sign(x) * torch.sqrt(x.abs())

def logpot(x):
    return torch.sign(x) * torch.log1p(x.abs())

def rollout(tr, load):
    if load:
        tr.load_checkpoint(load)
    env = tr.env
    obs, masks = env.reset()
    tr.model.eval()
    rev_path = torch.zeros(719, N, 2, device=tr.device)
    gap_abs = torch.zeros((), device=tr.device)
    infos = None
    with torch.no_grad():
        for t in range(719):
            with tr._autocast():
                out = tr.model.act(obs, masks)
            obs, masks, rew, dones, infos = env.step(out.actions)
            rev_path[t] = env.stat_sell_rev.float()
            gap_abs += rew.view(N, 2)[:, 0].abs().mean()
    return rev_path.cpu(), infos["money"].float().cpu(), \
        infos["sell_revenue"].float().cpu(), float(gap_abs / 719)

cfg = TrainConfig(
    run_name="_revprobe", device="auto",
    env=EnvConfig(backend="torch", n_envs=N, reward_mode="margin_econ",
                  margin_econ_symlog=True, margin_econ_pot="sqrt",
                  econ_melt_turns=720, seed0=137, stagger=False),
    model=ModelConfig(arch="joint", embed_dim=128, depth=4, n_heads=8),
    ppo=PPOTrainConfig(total_updates=1, horizon=64, minibatch_size=8192,
                       bf16=True, compile=False, collect_graphs=False,
                       eval_every=10**9, checkpoint_every=10**9, snapshot_every=0),
)
targets = [("RANDOM-INIT", None), ("CHAMPION", CKPT)]
if CKPT2:
    targets.append(("REV-TRAINED", CKPT2))
for tag, load in targets:
    tr = PPOTrainer(cfg)
    rev_path, money, rev_final, gap_step = rollout(tr, load)
    margin = money[:, 0] - money[:, 1]
    sign0 = torch.sign(margin)
    gap_total = sqrtpot(margin / 1000.0)         # gap pot is sqrt in this era
    print(f"===== REV PROBE [{tag}] =====")
    print(f"final rev: mean={rev_final.mean():.0f} p10={rev_final.flatten().kthvalue(max(1,int(0.1*rev_final.numel()))).values:.0f} "
          f"p90={rev_final.flatten().kthvalue(int(0.9*rev_final.numel())).values:.0f}")
    print(f"per-step |gap reward| mean: {gap_step:.5f}")
    for pot_name, pot in (("sqrt", sqrtpot), ("log", logpot)):
        # per-step rev stream: delta of pot(cum_rev/1000)
        pot_path = pot(rev_path / 1000.0)
        d = (pot_path[1:] - pot_path[:-1]).abs()
        own_total = pot(rev_final / 1000.0)
        # marginal value of +1k coins BANKED at the bell (gap slope at played
        # margins) vs +1k more REVENUE (beta * rev-pot slope at reached rev)
        mar_u = (margin.abs() / 1000.0).clamp(min=0.05)
        hold_marg = float((0.5 / torch.sqrt(mar_u)).mean())      # gap pot is sqrt
        rev_u = (rev_final / 1000.0).clamp(min=0.05)
        if pot_name == "sqrt":
            earn_slope = float((0.5 / torch.sqrt(rev_u)).mean())
        else:
            earn_slope = float((1.0 / (1.0 + rev_u)).mean())
        for b in BETAS:
            comp_total = gap_total.abs() + 1.0          # gap + sign magnitude
            share = (b * own_total.mean(dim=-1) /
                     (b * own_total.mean(dim=-1) + comp_total)).mean()
            step_sig = float(b * d.mean())
            # dominance at maturity: winner poor-rev vs loser rich-rev
            w = sign0 > 0
            tw = 1.0 + gap_total[w].abs() + b * own_total[w, 0]
            tl = -1.0 - gap_total[~w].abs() + b * own_total[~w, 0]
            viol = (tl.unsqueeze(0) > tw.unsqueeze(1)).float().mean() if w.any() and (~w).any() else torch.tensor(0.)
            hr = hold_marg / max(b * earn_slope, 1e-9)
            print(f"  {pot_name:4} beta={b:<4} obj-share={share:.1%} "
                  f"step-signal={step_sig:.5f} (vs gap {gap_step:.5f}) "
                  f"dominance-viol={viol:.2%} "
                  f"hold/earn-marginal={hr:.2f} (hold {hold_marg:.3f} vs earn {b*earn_slope:.3f} per 1k)")
print("REV PROBE DONE")

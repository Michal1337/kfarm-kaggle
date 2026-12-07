"""What does the policy actually DO about animals? (measure, don't theorize)

Distinguishes three very different failures that all look like "anim=0":
  1. never tries     — GOTO/FEED/CARE are rarely chosen at all
  2. can't target    — GOTO is chosen but destinations are ~random, so units
                       do not converge on tiles that need attention
  3. can't sustain   — the routine happens but not often enough to keep an
                       animal alive (needs feed+care EVERY day)

Reports, over real rollouts:
  - op mix (share of chosen ops per active unit)
  - GOTO destination quality: fraction of chosen targets that are a tile
    needing attention (unfed/uncared animal, or harvest-ready)
  - MISSED opportunities: fraction of turns where FEED/CARE was LEGAL for a
    unit but a different op was chosen
  - animal survival: placed animals at t=0 vs still alive later

Usage: action_probe.py <checkpoint> <tag> [n_envs] [turns]
"""
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch

from kfarm.rl.config import TrainConfig, EnvConfig, PPOTrainConfig
from kfarm.rl.net import ModelConfig
from kfarm.rl.ppo import PPOTrainer
from kfarm.rl import spec
from kfarm.rl.torch_env import K_PLANT

CKPT = sys.argv[1]
TAG = sys.argv[2] if len(sys.argv) > 2 else "probe"
N = int(sys.argv[3]) if len(sys.argv) > 3 else 128
TURNS = int(sys.argv[4]) if len(sys.argv) > 4 else 240
BANK = "bc/states/ref_states_v1.pt"

OP_FEED = spec.OP_SIMPLE.index("FEED") + spec.OP_PASS
OP_CARE = spec.OP_SIMPLE.index("CARE") + spec.OP_PASS
OP_HARV = spec.OP_SIMPLE.index("HARVEST") + spec.OP_PASS

cfg = TrainConfig(
    run_name="_actionprobe", device="auto",
    env=EnvConfig(backend="torch", n_envs=N, reward_mode="margin_econ",
                  margin_econ_symlog=True, margin_econ_pot="linear",
                  margin_econ_cap=200000.0, margin_econ_own_src="wealth",
                  margin_econ_beta=1.0, margin_econ_gap_coef=0.0,
                  margin_econ_sign_coef=0.0, value_land=True,
                  ref_state_bank=BANK, ref_state_frac=1.0,   # start rich: we are
                  seed0=4242, stagger=False,                 # testing UPKEEP
                  market_mode="fast", compile_unit=False, compile_obs=False,
                  compile_step=False, env_graphs=False),
    model=ModelConfig(arch="joint", embed_dim=128, depth=4, n_heads=8,
                      board_grid=5, aux_margin=False),
    ppo=PPOTrainConfig(total_updates=1, horizon=64, minibatch_size=8192,
                       bf16=False, compile=False, collect_graphs=False,
                       eval_every=10**9, checkpoint_every=10**9, snapshot_every=0),
)
tr = PPOTrainer(cfg)
tr.load_checkpoint(CKPT)
tr.model.eval()
env = tr.env
obs, masks = env.reset()

ops = Counter()
goto_good = goto_total = 0
feed_legal = feed_taken = care_legal = care_taken = 0
alive0 = float((env.animal > 0).sum(-1).float().mean())
alive_trace = []

with torch.no_grad():
    for t in range(TURNS):
        out = tr.model.act(obs, masks)
        a_op = out.actions["unit_op"]                      # [rows, U]
        a_tg = out.actions["unit_target"]
        act_u = obs["unit_active"].reshape(a_op.shape)
        m_op = masks["unit_op"]                            # [rows, U, N_OPS]

        sel = act_u
        for op_id, cnt in zip(*torch.unique(a_op[sel], return_counts=True)):
            ops[int(op_id)] += int(cnt)

        # missed opportunities: legal but not chosen
        fl = m_op[..., OP_FEED] & act_u
        cl = m_op[..., OP_CARE] & act_u
        feed_legal += int(fl.sum()); feed_taken += int((fl & (a_op == OP_FEED)).sum())
        care_legal += int(cl.sum()); care_taken += int((cl & (a_op == OP_CARE)).sum())

        # GOTO destination quality: does the target tile NEED attention?
        g = (a_op == spec._GOTO) & act_u
        if bool(g.any()):
            needs = ((env.animal > 0) & (~env.tended | ~env.cared)) | \
                    ((env.kind == K_PLANT) & (env.yieldu > 0))       # [N,P,G]
            needs_r = needs.reshape(-1, needs.shape[-1])             # [rows, G]
            tgt_needs = needs_r.gather(1, a_tg.clamp(0, needs_r.shape[1] - 1))
            goto_good += int((tgt_needs & g).sum())
            goto_total += int(g.sum())

        obs, masks, rew, dones, infos = env.step(out.actions)
        if t % 24 == 23:
            alive_trace.append(round(float((env.animal > 0).sum(-1).float().mean()), 2))

tot = max(sum(ops.values()), 1)
name = lambda i: (spec.OP_MOVES[i] if i < 4 else
                  ("GOTO" if i == spec._GOTO else
                   (spec.OP_SIMPLE[i - 4] if i < 15 else
                    ("PLANT" if i < spec._PICKUP0 else
                     ("PICKUP" if i < spec._PLACE0 else "PLACE")))))
print(f"===== ACTION PROBE [{TAG}] ckpt={CKPT} N={N} turns={TURNS} =====")
print("op mix (share of chosen ops by active units):")
agg = Counter()
for i, c in ops.items():
    agg[name(i)] += c
for k, c in agg.most_common(10):
    print(f"    {k:<10} {c / tot:>7.1%}")
print(f"\nGOTO chosen: {goto_total / tot:.1%} of ops")
if goto_total:
    print(f"GOTO destination NEEDS attention: {goto_good / goto_total:.1%} "
          f"(random baseline ~ fraction of tiles needing attention)")
print(f"\nFEED  legal {feed_legal:>7}  taken {feed_taken:>7}  "
      f"-> taken when legal: {feed_taken / max(feed_legal, 1):.1%}")
print(f"CARE  legal {care_legal:>7}  taken {care_taken:>7}  "
      f"-> taken when legal: {care_taken / max(care_legal, 1):.1%}")
print(f"\nanimals/seat at start: {alive0:.2f}")
print(f"animals/seat per day : {alive_trace}")
print("ACTION PROBE DONE")

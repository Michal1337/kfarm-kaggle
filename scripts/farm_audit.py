"""Farm behavior audit: what does a checkpoint's policy actually DO?

Usage: farm_audit.py <checkpoint> <tag>

Counts the structural levers per episode: land purchases (final quadrants),
hired hands, animals placed, care-bonus usage, tile utilization, and the
affordability picture (fraction of turns with cash >= next land price).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch

from kfarm.rl.config import TrainConfig, EnvConfig, PPOTrainConfig
from kfarm.rl.net import ModelConfig
from kfarm.rl.ppo import PPOTrainer

CKPT, TAG = sys.argv[1], sys.argv[2]
N = int(sys.argv[3]) if len(sys.argv) > 3 else 1024
cfg = TrainConfig(
    run_name="_farmaudit", device="auto",
    env=EnvConfig(backend="torch", n_envs=N, reward_mode="margin_econ",
                  margin_econ_symlog=True, margin_econ_pot="sqrt",
                  econ_melt_turns=720, seed0=131, stagger=False,
                  compile_unit=False, compile_obs=False, compile_step=False),
    model=ModelConfig(arch="joint", embed_dim=128, depth=4, n_heads=8),
    ppo=PPOTrainConfig(total_updates=1, horizon=64, minibatch_size=8192,
                       bf16=False, compile=False, collect_graphs=False,
                       eval_every=10**9, checkpoint_every=10**9, snapshot_every=0),
)
tr = PPOTrainer(cfg)
tr.load_checkpoint(CKPT)
env = tr.env
obs, masks = env.reset()
tr.model.eval()

from kfarm.rl.torch_env import K_PLANT
from kfarm.rl import spec

afford_steps = torch.zeros((), device=tr.device)
cash_hi = torch.zeros(N, 2, device=tr.device)   # max mid-episode cash
snap = None
# hands reset NIGHTLY, so the old t=717 snapshot only measured final-day
# hiring — which melt makes pointless. Trace midday hands for every day.
day_hands = []
with torch.no_grad():
    for t in range(719):
        with tr._autocast():
            out = tr.model.act(obs, masks)
        obs, masks, rew, dones, infos = env.step(out.actions)
        n_extra = (env.quads - 1).clamp(0, 2)
        nxt = env.land_prices.gather(0, n_extra.reshape(-1)).reshape(N, 2).float()
        can = (env.money.float() >= nxt) & (env.quads < 4)
        afford_steps += can.float().mean()
        cash_hi = torch.maximum(cash_hi, env.money.float())
        if t % 24 == 12:                 # midday: after morning hires
            day_hands.append(round(float(env.n_hands.float().mean()), 2))
        if t == 717:                     # env auto-resets at done: snapshot first
            snap = (env.quads.clone(), env.n_hands.clone(),
                    env.animal.clone(), env.bonus.clone(), env.kind.clone(),
                    env.crop.clone(), env.shed.clone(), env.uinv.clone())
        if bool(dones.any()):
            money = infos["money"].float()
            f_srev = infos["sell_revenue"].float()
            f_units = infos["sell_units"].float()
            f_harv = infos["harvested"].float()
            f_plants = infos["plants"].float()

s_quads, s_hands, s_animal, s_bonus, s_kind, s_crop, s_shed, s_uinv = snap
from kfarm.rl.torch_env import NP as _NP, K_COOP, K_PASTURE
print(f"===== FARM AUDIT [{TAG}] ckpt={CKPT} N={N} =====")
print(f"money final: mean={money.mean():.0f} p90={money.flatten().kthvalue(int(0.9*money.numel())).values:.0f} max={money.max():.0f}")
print(f"mid-episode cash: mean-of-max={cash_hi.mean():.0f}  (land affordable whenever cash >= next price)")
print(f"afford fraction (turns with cash >= next land price, quads<4): {float(afford_steps/719):.1%}")
print(f"quads owned at t=717: mean={s_quads.float().mean():.2f}  dist:",
      {int(q): int((s_quads == q).sum()) for q in range(1, 5)})
print(f"hands hired at t=717: mean={s_hands.float().mean():.2f}  any-hand episodes: {float((s_hands > 0).float().mean()):.1%}")
print(f"hands MIDDAY by day : {day_hands}")
print(f"hands midday mean d5-25: {sum(day_hands[5:26])/max(len(day_hands[5:26]),1):.2f}")
anim = (s_animal > 0)
print(f"animal tiles at t=717: mean={anim.float().sum(-1).mean():.2f}")
print(f"care bonus (pending, animal tiles): mean={s_bonus.float()[anim].mean() if bool(anim.any()) else -1:.2f}")
plant = (s_kind == K_PLANT)
print(f"planted tiles at t=717: mean={plant.float().sum(-1).mean():.2f}")
# WHAT is grown/kept — the strategy comparison vs the reference agents
# (their meta plan: 8 cows, 5 sheep, 6 strawberry, 3 quadrants)
print("crop mix on planted tiles:",
      {spec.CROP_LIST[c]: round(float((s_crop[plant] == c).float().mean()), 3)
       for c in range(len(spec.CROP_LIST))
       if bool((s_crop[plant] == c).any())} if bool(plant.any()) else "none")
# WHICH LINK OF THE ANIMAL CHAIN BREAKS: bought (in shed) -> carried
# (in a unit inventory) -> placed (on a tile) -> cared for
print(f"animal chain: in shed={float(s_shed[:, :, _NP:].sum(-1).float().mean()):.2f}  "
      f"carried={float(s_uinv[:, :, :, _NP:].sum((-1, -2)).float().mean()):.2f}  "
      f"placed={float((s_animal > 0).float().sum(-1).mean()):.2f}  "
      f"structures built={float(((s_kind == K_COOP) | (s_kind == K_PASTURE)).float().sum(-1).mean()):.2f}")
print("animal mix (tiles per episode):",
      {spec.ANIMAL_LIST[a]: round(float((s_animal == a + 1).float().sum(-1).mean()), 2)
       for a in range(len(spec.ANIMAL_LIST))
       if bool((s_animal == a + 1).any())} if bool(anim.any()) else "none")
print("--- churn-vs-skill discriminator (per episode, per seat) ---")
print(f"sell revenue: mean={f_srev.mean():.0f}   sell units: mean={f_units.mean():.0f}")
ppu = (f_srev / f_units.clamp(min=1))
print(f"realized price/unit: mean={ppu.mean():.2f} p90={ppu.flatten().kthvalue(int(0.9*ppu.numel())).values:.2f}")
# NOTE: stat_harvest counts UNITS harvested, not harvest EVENTS. Mislabelling
# this once produced a false "real farming" verdict on the S10 churn run.
print(f"harvested UNITS: mean={f_harv.mean():.0f}   sold/harvested ratio: "
      f"{float(f_units.sum()/f_harv.sum().clamp(min=1)):.2f}  (>>1 => reselling bought goods)")
print(f"plantings: mean={f_plants.mean():.0f}   units/planting: {float(f_units.sum()/f_plants.sum().clamp(min=1)):.2f}")
print("(resale churn = units far beyond production or price/unit pinned at")
print(" the buy-sell spread; skill = units ~ production, higher price/unit)")
print("AUDIT DONE")

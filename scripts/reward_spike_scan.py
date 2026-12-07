"""Attribute every large reward step in a real episode to its cause.

Bugs in this phi have always announced themselves as reward landing where no
action was taken (the chore sawtooth, the fired-count lag). This drives the
clone through full episodes, records seat-0's dense reward every step, and
fingerprints each step's state change. Steps with |r| large and NO
fingerprint -- no money moved, nothing harvested/delivered/bought/died --
are the smoking guns.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from kfarm.rl.config import TrainConfig
from kfarm.rl.net import KfarmNet2
from kfarm.rl.torch_env import TorchVecEnv, K_PLANT, K_WEED

KW = dict(reward_mode="margin_econ", econ_melt_turns=0, margin_econ_symlog=True,
          margin_econ_pot="sqrt", margin_econ_beta=0.0,
          margin_econ_own_src="wealth", phi_liquid=True, phi_stream_beta=1.0,
          phi_stream_tiers=True, phi_manure_beta=1.0, phi_crop_streams=True,
          phi_animal_produce_only=True, phi_crop_produce_only=True,
          phi_terminal_zero=True, phi_tile_discount=1.0, value_land=False)
cfg = TrainConfig.from_yaml("configs/prodphi_ladderref.yaml")
net = KfarmNet2(cfg.model)
ck = torch.load("runs/bc2_clone_100k_v3.pt", map_location="cpu", weights_only=True)
st = ck["model"] if "model" in ck else ck
net.load_state_dict(st, strict=False)
net.eval()
env = TorchVecEnv(2, device="cpu", obs_mode="v2", market_mode="fast",
                  compile_unit=False, compile_obs=False, compile_step=False,
                  seed=41, stagger=False, **KW)
obs, masks = env.reset()
E, S = 0, 0                                     # env 0, seat 0

def snap():
    return dict(money=float(env.money[E, S]),
                yu=env.yieldu[E, S].clone(), kind=env.kind[E, S].clone(),
                anim=env.animal[E, S].clone(), shed=int(env.shed[E, S].sum()),
                seeds=int(env.seeds[E, S].sum()),
                carried=int(env.uinv[E, S].sum()),
                quads=int(env.quads[E, S]), hands=int(env.n_hands[E, S]),
                fert=env.fert_avail[E, S].clone())

prev = snap()
events = []
hour_abs = torch.zeros(24)
with torch.no_grad():
    for t in range(719):
        out = net.act(obs, masks, deterministic=True)
        acts = {k: v.clone() for k, v in out.actions.items()}
        # seat 1 PASSes: the reward is a GAP, so a live opponent pollutes
        # attribution -- with seat 1 idle, every step's r belongs to seat 0
        for k, v in acts.items():
            v[1::2] = 0
        obs, masks, r, d, i = env.step(acts)
        r0 = float(r.view(2, 2)[E, S])
        cur = snap()
        fp = []
        dm = cur["money"] - prev["money"]
        if abs(dm) > 0.5: fp.append(f"money{dm:+.0f}")
        dyu = int((cur["yu"] - prev["yu"]).sum())
        if dyu: fp.append(f"yieldu{dyu:+d}")
        dsh = cur["shed"] - prev["shed"]
        if dsh: fp.append(f"shed{dsh:+d}")
        dca = cur["carried"] - prev["carried"]
        if dca: fp.append(f"carried{dca:+d}")
        dse = cur["seeds"] - prev["seeds"]
        if dse: fp.append(f"seeds{dse:+d}")
        if cur["quads"] != prev["quads"]: fp.append("LAND")
        if cur["hands"] != prev["hands"]: fp.append(f"hands{cur['hands']-prev['hands']:+d}")
        nw = int(((prev["kind"] == K_PLANT) & (cur["kind"] == K_WEED)).sum())
        if nw: fp.append(f"WEEDED x{nw}")
        na = int(((prev["anim"] > 0) & (cur["anim"] == 0)).sum())
        if na: fp.append(f"ANIMAL DIED x{na}")
        npl = int(((prev["kind"] != K_PLANT) & (cur["kind"] == K_PLANT)).sum())
        if npl: fp.append(f"planted x{npl}")
        nan_ = int(((prev["anim"] == 0) & (cur["anim"] > 0)).sum())
        if nan_: fp.append(f"placed x{nan_}")
        dfert = int(cur["fert"].sum()) - int(prev["fert"].sum())
        if dfert: fp.append(f"fert_avail{dfert:+d}")
        events.append((t, r0, ", ".join(fp) if fp else "NOTHING"))
        hour_abs[t % 24] += abs(r0)
        prev = cur

events.sort(key=lambda e: -abs(e[1]))
print("top 18 |reward| steps, seat 0:")
for t, r0, fp in events[:18]:
    print(f"  t={t:>3} (day {t//24} h{t%24:>2})  r={r0:+8.3f}   {fp}")
print("\nlarge |r| with NO state fingerprint (the smoking-gun class):")
ghosts = [(t, r0) for t, r0, fp in events if fp == "NOTHING" and abs(r0) > 0.05]
for t, r0 in ghosts[:10]:
    print(f"  t={t:>3} (day {t//24} h{t%24:>2})  r={r0:+8.3f}")
print(f"  total: {len(ghosts)} steps  (|r|>0.05, nothing changed for seat 0)")
print("\nsum |r| by hour of day (0=post-midnight):")
print("  " + " ".join(f"{float(hour_abs[h]):5.1f}" for h in range(24)))

"""Hunt the torch-2.11 inductor miscompilation in KfarmNet2._distributions.

A: standalone compiled-vs-eager checks of suspect free functions.
B: compile _distributions with torch.compiler.disable on ONE candidate at a
   time; the variant that goes clean names the culprit.
Evidence so far (diag_v2b 1753152): full compile = NaN in fp32 AND bf16;
eager clean; trunk-only compile clean and bitwise-matching eager stats.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
import torch._dynamo as dynamo

import kfarm.rl.net as N
import kfarm.rl.spec as S2
from kfarm.rl.net import ModelConfig, masked_categorical
from kfarm.rl.torch_env import TorchVecEnv

dev = "cuda"
print("torch", torch.__version__, torch.cuda.get_device_name(0), flush=True)

# ---------------- A: standalone function checks ----------------
def check(name, fn, args, autocast):
    dynamo.reset()
    cfn = torch.compile(fn)
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16, enabled=autocast):
        a = fn(*args)
        b = cfn(*args)
        b = cfn(*args)          # second call: post-warmup codepath
    na = int(torch.isnan(a).sum())
    nb = int(torch.isnan(b).sum())
    d = float((a.float() - b.float()).abs().max()) if na == 0 and nb == 0 else float("nan")
    print(f"[A:{name} ac={int(autocast)}] eagerNaN={na} compiledNaN={nb} maxdiff={d:.3e}", flush=True)

k, smin, smax = 4, -3.0, 3.5
params = torch.randn(4096, 20, 3 * k, device=dev)
lo = torch.ones(4096, 20, dtype=torch.long, device=dev)
hi = torch.randint(1, 101, (4096, 20), device=dev)
hi[:64] = 1                                   # lo == hi edge rows
logits = torch.randn(4096, 20, 100, device=dev)
mask = torch.rand(4096, 20, 100, device=dev) > 0.5
mask[..., 0] |= ~mask.any(-1)
for ac in (False, True):
    check("mix_grid2", N.mix_grid2, (params, lo, hi, k, smin, smax, 100), ac)
    check("masked_cat", masked_categorical, (logits, mask), ac)

# ---------------- B: module-level variant bisect ----------------
env = TorchVecEnv(2048, device=dev, obs_mode="v2", reward_mode="margin_econ",
                  margin_econ_symlog=True, margin_econ_pot="sqrt",
                  phi_liquid=True, value_land=True, stagger=True,
                  econ_melt_turns=720, seed=127)
net = N.KfarmNet2(ModelConfig(arch="v2", board_grid=5, embed_dim=128,
                              depth=4, n_heads=8, mixture_k=4)).to(dev)
net.eval()
obs, masks = env._observe()
with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
    for _ in range(8):
        out = net.act(obs, masks)
        obs, masks, *_ = env.step(out.actions)
    out = net.act(obs, masks)
acts = {kk: out.actions[kk].clone() for kk in S2.ACTION_SPEC2}
obs_s = {kk: v.clone() for kk, v in obs.items()}
masks_s = {kk: v.clone() for kk, v in masks.items()}

orig = dict(grid=N.mix_grid2, mcat=N.masked_categorical,
            tgt=N.KfarmNet2._target_logits,
            ub=S2.unit_amount_bounds, fb=S2.farm_amount_bounds)

def restore():
    N.mix_grid2 = orig["grid"]
    N.masked_categorical = orig["mcat"]
    N.KfarmNet2._target_logits = orig["tgt"]
    S2.unit_amount_bounds = orig["ub"]
    S2.farm_amount_bounds = orig["fb"]

def variant(name, **patch):
    dynamo.reset()
    if "grid" in patch: N.mix_grid2 = patch["grid"]
    if "mcat" in patch: N.masked_categorical = patch["mcat"]
    if "tgt" in patch: N.KfarmNet2._target_logits = patch["tgt"]
    if "ub" in patch: S2.unit_amount_bounds = patch["ub"]
    if "fb" in patch: S2.farm_amount_bounds = patch["fb"]
    try:
        fn = torch.compile(net._distributions)
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            logp, vv, mm = fn(obs_s, masks_s, acts)
            logp, vv, mm = fn(obs_s, masks_s, acts)
        bad = [h for h, t in logp.items() if torch.isnan(t).any()]
        if torch.isnan(vv).any(): bad.append("value")
        print(f"[B:{name}] NaN: {bad or 'CLEAN'}", flush=True)
    except Exception as e:
        print(f"[B:{name}] EXC {type(e).__name__}: {e}", flush=True)
    finally:
        restore()

dis = torch.compiler.disable
variant("all-compiled-REPRO")
variant("eager-mix_grid2", grid=dis(orig["grid"]))
variant("eager-masked_cat", mcat=dis(orig["mcat"]))
variant("eager-target", tgt=dis(orig["tgt"]))
variant("eager-bounds", ub=dis(orig["ub"]), fb=dis(orig["fb"]))
print("HUNT DONE", flush=True)

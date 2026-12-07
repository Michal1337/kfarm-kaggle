"""Is the kl~0.25 storm a collect-vs-update logp MISMATCH (fake ratios),
and is it bf16-quantization of the clone's saturated logits?

For clone and champion: sample actions via act() and recompute their
logp via evaluate_actions on the SAME weights — any nonzero gap is pure
path mismatch (policy hasn't moved). Measured in fp32 and under bf16
autocast (the training precision). Prediction: fp32 ~0 for both; bf16
large for the clone, small for the champion.
"""

import sys

import torch

sys.path.insert(0, ".")

from kfarm.rl import spec
from kfarm.rl.net import ModelConfig
from kfarm.rl.net import KfarmNet2
from kfarm.rl.torch_env import TorchVecEnv

U = spec.MAX_UNITS


def load(path):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    st = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    st = {(k[10:] if k.startswith("_orig_mod.") else k): v
          for k, v in st.items()}
    m = KfarmNet2(ModelConfig(arch="v2", board_grid=5, embed_dim=128,
                              depth=4, n_heads=8, mixture_k=4,
                              amount_stats="sampled", aux_margin=False))
    m.load_state_dict(st)
    m.eval()
    return m


def gap(model, obs, masks, bf16):
    with torch.no_grad():
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
            out = model.act(obs, masks)
            lp2 = model.evaluate_actions(obs, masks, out.actions, out.used)[0]
    d = (out.logp - lp2).float()
    return float(d.abs().mean()), float(d.abs().max())


def main():
    env = TorchVecEnv(48, device="cpu", obs_mode="v2", market_mode="fast",
                      compile_unit=False, compile_obs=False,
                      compile_step=False)
    env.reset()
    warm = load("runs/bc2_ep10_weights.pt")
    with torch.no_grad():
        for _ in range(240):
            o, m = env._observe()
            env.step(warm.act(o, m).actions)
    obs, masks = env._observe()

    for name, path in (("clone-ep10", "runs/bc2_ep10_weights.pt"),
                       ("champion", "runs/v2_champ_frozen.pt")):
        model = load(path)
        f_mean, f_max = gap(model, obs, masks, bf16=False)
        b_mean, b_max = gap(model, obs, masks, bf16=True)
        print(f"[{name}] collect-vs-update |dlogp|  "
              f"fp32: mean {f_mean:.5f} max {f_max:.4f}   "
              f"bf16: mean {b_mean:.4f} max {b_max:.3f}")
    # logit-magnitude forensics: how saturated are the verb heads?
    for name, path in (("clone-ep10", "runs/bc2_ep10_weights.pt"),
                       ("champion", "runs/v2_champ_frozen.pt")):
        model = load(path)
        with torch.no_grad():
            tiles_r, us, fs, a_s, hl, val_h = model._streams(obs)
            vl = model.head_verb(us)
        print(f"[{name}] verb-head logits: |p95| "
              f"{vl.abs().quantile(0.95):.1f}  |max| {vl.abs().max():.1f}")


if __name__ == "__main__":
    main()

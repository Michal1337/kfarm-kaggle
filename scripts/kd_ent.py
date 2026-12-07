"""Why does ONE PPO step on the BC clone produce KL ~0.25?

Procedure, run identically on the clone AND the champion (control):
  1. roll the policy to mid-game states, take one batch (obs, masks,
     actions, used, logp) from its own act()
  2. apply ONE Adam step (lr 1e-4, fresh moments) on the PPO clip loss
     with standard-normal advantages (a fresh critic's noise)
  3. re-evaluate: total approx-KL and PER-HEAD |delta logp| attribution
     (head h's contribution isolated by zeroing its used-flags:
      lp_h = lp(all) - lp(all except h))

The champion trained under PPO, so its one-step KL is the sane baseline;
whichever heads blow out on the clone but not the champion are the
supervised-fit pathology to operate on.
"""

import sys

import torch

sys.path.insert(0, ".")

from kfarm.rl import spec
from kfarm.rl.net import ModelConfig
from kfarm.rl.net import HEAD_ORDER, KfarmNet2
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
    return m


def lp_of(model, obs, masks, actions, used):
    out = model.evaluate_actions(obs, masks, actions, used)
    return out[0]


def per_head_lp(model, obs, masks, actions, used):
    with torch.no_grad():
        full = lp_of(model, obs, masks, actions, used)
        parts = {}
        for h in HEAD_ORDER:
            u2 = dict(used)
            u2[h] = torch.zeros_like(used[h])
            parts[h] = full - lp_of(model, obs, masks, actions, u2)
    return full, parts


def diag(name, model, obs, masks):
    model.train()
    with torch.no_grad():
        out = model.act(obs, masks)
    actions = {k: v for k, v in out.actions.items()}
    used = out.used
    lp_old = out.logp.detach()

    full0, parts0 = per_head_lp(model, obs, masks, actions, used)
    torch.manual_seed(7)
    adv = torch.randn_like(lp_old)
    opt = torch.optim.Adam(model.parameters(), lr=1e-4)
    lp = lp_of(model, obs, masks, actions, used)
    ratio = (lp - lp_old).exp()
    loss = -torch.min(ratio * adv,
                      ratio.clamp(0.8, 1.2) * adv).mean()
    opt.zero_grad()
    loss.backward()
    gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
    opt.step()

    full1, parts1 = per_head_lp(model, obs, masks, actions, used)
    kl = (full0 - full1).mean()
    print(f"\n[{name}] one-step approx_kl={float(kl):+.4f}  "
          f"grad_norm(preclip)={float(gnorm):.2f}  "
          f"|dlp| total={float((full1 - full0).abs().mean()):.4f}")
    rank = sorted(parts0, key=lambda h: -float(
        (parts1[h] - parts0[h]).abs().mean()))
    for h in rank:
        d = float((parts1[h] - parts0[h]).abs().mean())
        base = float(parts0[h].abs().mean())
        print(f"  {h:14} |dlp|={d:8.4f}   (baseline |lp_h|={base:8.3f})")


def main():
    env = TorchVecEnv(48, device="cpu", obs_mode="v2", market_mode="fast",
                      compile_unit=False, compile_obs=False,
                      compile_step=False)
    env.reset()
    warm = load("runs/bc2_clone_ladder3d_ent.pt")
    with torch.no_grad():
        for _ in range(240):                      # reach mid-game states
            o, m = env._observe()
            env.step(warm.act(o, m).actions)
    obs, masks = env._observe()
    obs = {k: v.clone() for k, v in obs.items()}
    masks = {k: v.clone() for k, v in masks.items()}

    diag("clone-ent", load("runs/bc2_clone_ladder3d_ent.pt"), obs, masks)
    diag("champion", load("runs/v2_champ_frozen.pt"), obs, masks)


if __name__ == "__main__":
    main()

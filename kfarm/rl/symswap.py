"""Seat-swap data augmentation: the label-removal fix for role equilibria.

Every collected game is equally valid with seats relabeled. Training on
mirrored copies makes the data distribution exactly seat-exchangeable, so
seat-conditioned conventions (the 68/32 presser/yielder split) get
counter-trained by their own reflection every update and stop being fixed
points. Buffer-side permutations only — no schema change, no extra
forwards, no arch surgery.

Joint layout (encode_joint):
  tiles   [B, 2G, C]   seat0's G tiles then seat1's -> swap halves
  products[B, NP, C]   shared market view           -> unchanged
  gpub    [B, Cg]      paired slots swap, money-diff negates (see maps)
  units/readers/shed/unit_active/unit_tile  [B, P, ...] -> flip P
Masks/actions/used/logp/value/adv/... are ROW tensors with rows interleaved
[2g, 2g+1] -> swap adjacent pairs.
"""

import torch

# gpub slot semantics (joint.py): 0-4 clock | 5/6 money self/opp | 7 signed
# money diff | 8/9 quads | 10/11 next land cost | 12/13 hires today |
# 14/15 hands | 16 shops | 17 turns remaining | 18.. per-shop counts
GPUB_PAIRS = ((5, 6), (8, 9), (10, 11), (12, 13), (14, 15))
GPUB_NEGATE = (7,)

_P_KEYS = ("units", "readers", "shed", "unit_active", "unit_tile",
           "unit_last_verb")


def swap_joint_obs(obs):
    """Return the seat-mirrored copy of a (batched) joint obs dict."""
    out = {}
    t = obs["tiles"]
    B, TT, C = t.shape
    out["tiles"] = t.view(B, 2, TT // 2, C).flip(1).reshape(B, TT, C)
    out["products"] = obs["products"]
    g = obs["gpub"].clone()
    for a, b in GPUB_PAIRS:
        g[:, a], g[:, b] = obs["gpub"][:, b], obs["gpub"][:, a]
    for c in GPUB_NEGATE:
        g[:, c] = -obs["gpub"][:, c]
    out["gpub"] = g
    for k in _P_KEYS:
        out[k] = obs[k].flip(1)
    return out


def swap_rows(x):
    """Swap adjacent (seat0, seat1) row pairs of a row-major tensor."""
    n = x.shape[0]
    return x.view(n // 2, 2, *x.shape[1:]).flip(1).reshape(x.shape)


def swap_row_dict(d):
    return {k: swap_rows(v) for k, v in d.items()}


def swap_env_state_(env):
    """Swap the two seats of a TorchVecEnv IN PLACE (test helper)."""
    for name in ("money", "shed", "seeds", "uinv", "pos", "n_hands",
                 "hires_today", "quads", "kind", "crop", "animal", "day0",
                 "yieldu", "tended", "cared", "consec", "fert_until",
                 "fert_avail", "bonus", "lifespan", "_prev_money",
                 "_phi_prev", "_own_pot_prev"):
        t = getattr(env, name)
        t.copy_(t[:, [1, 0]].clone())
    env._gap_pot_prev.neg_()

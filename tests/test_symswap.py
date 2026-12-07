"""Seat-swap augmentation correctness: permuted encoding == encoding of the
seat-swapped state, bit for bit, for obs and masks, across random play."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from kfarm.rl import spec
from kfarm.rl.symswap import swap_joint_obs, swap_row_dict, swap_env_state_
from kfarm.rl.torch_env import TorchVecEnv
from kfarm.rl.net import encode_joint_masks


def rand_actions(env, g):
    rows = env.rows
    return {"unit_op": torch.randint(0, spec.N_OPS, (rows, spec.MAX_UNITS), generator=g),
            "unit_qty": torch.randint(0, 20, (rows, spec.MAX_UNITS), generator=g),
            "sell": torch.randint(0, 40, (rows, 9), generator=g),
            "buy": torch.randint(0, 5, (rows, 2), generator=g),
            "buy_seed": torch.randint(0, 6, (rows, 5), generator=g),
            "buy_animal": torch.randint(0, 2, (rows, 3), generator=g),
            "hire": torch.randint(0, 3, (rows, 1), generator=g),
            "land": torch.randint(0, 2, (rows, 1), generator=g)}


def main():
    torch.manual_seed(0)
    g = torch.Generator().manual_seed(31)
    env = TorchVecEnv(8, seed=13, obs_mode="joint", reward_mode="margin_econ",
                      margin_econ_symlog=True)
    env.reset()
    checked = 0
    for t in range(260):
        env.step(rand_actions(env, g))
        if t % 40 != 17:
            continue
        obs, masks = encode_joint_masks(env)
        obs_sw = swap_joint_obs({k: v.clone() for k, v in obs.items()})
        masks_sw = swap_row_dict({k: v.clone() for k, v in masks.items()})
        swap_env_state_(env)
        obs2, masks2 = encode_joint_masks(env)
        swap_env_state_(env)               # restore
        for k in obs2:
            a, b = obs_sw[k], obs2[k]
            assert a.dtype == b.dtype and a.shape == b.shape, k
            assert torch.equal(a, b), \
                f"obs[{k}] mismatch at t={t}: maxdiff={(a.float()-b.float()).abs().max()}"
        for k in masks2:
            assert torch.equal(masks_sw[k], masks2[k]), f"masks[{k}] mismatch at t={t}"
        checked += 1
    print(f"seat-swap equivalence: {checked} checkpoints, all obs+masks bit-exact. OK")


if __name__ == "__main__":
    main()

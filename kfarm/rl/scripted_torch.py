"""Vectorized scripted policies emitting head-native actions for TorchVecEnv.

torch_starter(env) reproduces the official starter bot (single-tile carrot
loop) through the same head/grounding pipeline the model uses, so policy-vs-
scripted evals run entirely on-device. Expected self-play score ~3.5k money
(the official starter's known level).
"""

import torch

from . import spec
from .torch_env import K_EMPTY, K_PLANT, NP, NC, NA, P, U

CARROT = spec.CROP_LIST.index("CARROT")          # 1
CARROT_MYD = 3
OP_WATER, OP_HARVEST = 6, 7
OP_PLANT_CARROT = spec._PLANT0 + CARROT


def torch_starter(env):
    """Head-native actions [2N, ...] for every seat (caller selects rows)."""
    N, d = env.N, env.device
    rows = 2 * N
    z = lambda *s: torch.zeros(*s, dtype=torch.long, device=d)
    act = {
        "unit_op": torch.full((rows, U), spec.OP_PASS, dtype=torch.long, device=d),
        # the starter never issues GOTO, but the env indexes this key
        # unconditionally, so the scripted dict must be action-spec complete
        "unit_target": z(rows, U),
        "unit_qty": z(rows, U),
        "sell": z(rows, NP),
        "buy": z(rows, 2),
        "buy_seed": z(rows, NC),
        "buy_animal": z(rows, NA),
        "hire": z(rows, 1),
        "land": z(rows, 1),
    }
    day = env.t // 24
    pos = env.pos[:, :, 0]                                   # farmer
    kind = env.kind.gather(2, pos.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    crop = env.crop.gather(2, pos.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    day0 = env.day0.gather(2, pos.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    watered = env.tended.gather(2, pos.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    seeds = env.seeds[:, :, CARROT]
    stock = env.shed[:, :, CARROT]
    money = env.money

    # market: sell all carrots; buy 1 seed when none held and affordable
    sell_c = torch.where(stock > 0, stock, torch.zeros_like(stock))
    act["sell"][:, CARROT] = sell_c.reshape(rows)
    buy = (seeds == 0) & (money >= 20)
    act["buy_seed"][:, CARROT] = buy.long().reshape(rows)    # exact count: 1 seed

    # farmer op
    on_carrot = (kind == K_PLANT) & (crop == CARROT)
    age = day - day0
    harvest = on_carrot & (age >= CARROT_MYD)
    water = on_carrot & ~harvest & ~watered
    plant = (kind == K_EMPTY) & (seeds > 0)
    op = torch.full_like(pos, spec.OP_PASS)
    op = torch.where(plant, torch.full_like(op, OP_PLANT_CARROT), op)
    op = torch.where(water, torch.full_like(op, OP_WATER), op)
    op = torch.where(harvest, torch.full_like(op, OP_HARVEST), op)
    act["unit_op"][:, 0] = op.reshape(rows)
    return act


SCRIPTED_TORCH = {"starter": torch_starter}

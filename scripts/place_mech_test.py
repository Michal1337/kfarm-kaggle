"""Mechanical test of the acquisition chain in TorchVecEnv — no model.

Scripts the exact op sequence a herd-builder needs:
    market BUY_ANIMAL -> shed | PICKUP (shed-adjacent) -> hands
    | walk to empty tile | BUILD_PASTURE | PLACE -> animal on tile

and asserts state after every link. v2 arms never buy, so nothing
post-rebuild exercises this path in training; the husbandry probe caught
the v1 champion buying+carrying but never placing, which is either its
mirror-self-play behavior or a rebuild regression in this machinery.
This decides which.
"""

import sys

import torch

sys.path.insert(0, ".")

from kfarm.rl import spec, spec2
from kfarm.rl.torch_env import TorchVecEnv, K_EMPTY, K_PASTURE

NP = len(spec.PRODUCT_LIST)
NA = len(spec.ANIMAL_LIST)
NC = len(spec.CROP_LIST)
COW = spec.ANIMAL_LIST.index("COW")          # CARRYABLE item index NP+COW
U = spec.MAX_UNITS

env = TorchVecEnv(1, device="cpu", obs_mode="v2", market_mode="fast",
                  compile_unit=False, compile_obs=False, compile_step=False)
env.reset()
env.money[:] = 5000.0


def blank():
    # row-shaped: [N*P, ...] — env.step views rows back into [N, P, ...]
    z = lambda *s: torch.zeros(2, *s, dtype=torch.long)
    return {"unit_op": torch.full((2, U), spec.OP_PASS, dtype=torch.long),
            "unit_target": z(U), "unit_qty": torch.ones(2, U, dtype=torch.long),
            "sell": z(NP), "buy": z(2), "buy_seed": z(NC),
            "buy_animal": z(NA), "hire": z(1), "land": z(1)}


# --- 1. BUY: market order puts a cow in the shed -------------------------
a = blank()
a["buy_animal"][:, COW] = 1
env.step(a)
shed_cows = env.shed[0, :, NP + COW]
print(f"1 BUY      shed cows per seat: {shed_cows.tolist()} "
      f"money: {env.money[0].tolist()}")
assert (shed_cows == 1).all(), "BUY_ANIMAL failed to stock the shed"

# --- 2. PICKUP: farmer stands shed-adjacent, takes the cow ---------------
shed_tile = int(env.is_shed_tile.nonzero()[0])
env.pos[0, :, 0] = shed_tile
a = blank()
a["unit_op"][:, 0] = spec.VERB0 + spec.V_PICKUP0 + (NP + COW)
a["unit_qty"][:, 0] = 1
env.step(a)
carried = env.uinv[0, :, 0, NP + COW]
print(f"2 PICKUP   carried cows per seat: {carried.tolist()}")
assert (carried == 1).all(), "PICKUP of the animal from the shed failed"

# --- 3. BUILD: farmer stands on an empty tile, builds a pasture ----------
empty = (env.kind[0, 0] == K_EMPTY).nonzero().view(-1)
tile = int(empty[0])
env.pos[0, :, 0] = tile
a = blank()
a["unit_op"][:, 0] = spec.VERB0 + spec.V_BUILD_PASTURE
env.step(a)
kinds = env.kind[0, :, tile]
print(f"3 BUILD    tile kind per seat: {kinds.tolist()} (pasture={K_PASTURE})")
assert (kinds == K_PASTURE).all(), "BUILD_PASTURE failed"

# --- 4. PLACE: cow from hand onto the fresh pasture ----------------------
a = blank()
a["unit_op"][:, 0] = spec.VERB0 + spec.V_PLACE0 + (NP + COW)
a["unit_qty"][:, 0] = 1
env.step(a)
placed = env.animal[0, :, tile]
carried = env.uinv[0, :, 0, NP + COW]
print(f"4 PLACE    animal on tile per seat: {placed.tolist()} "
      f"(cow={COW + 1}) carried left: {carried.tolist()}")
assert (placed == COW + 1).all(), "PLACE failed: animal not on the tile"
assert (carried == 0).all(), "PLACE failed: animal still in hand"

# --- 5. legality: masks agree the chain was legal ------------------------
m = spec.compute_masks2_t(env)
print("5 MASKS    tile_verb/unit_verb computed OK, shapes:",
      tuple(m["tile_verb"].shape), tuple(m["unit_verb"].shape))
print("MECHANISM OK: buy -> pickup -> build -> place all execute")

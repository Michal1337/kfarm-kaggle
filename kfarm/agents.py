"""Built-in agents.

pass_agent / random_agent / starter_agent are ports of the official ones.
exerciser_agent is ours: a deterministic branch-coverage agent for parity
testing — it hits every op and market order type (including malformed ones)
with behavior that is a pure function of (step, player), so the same actions
are produced inside the official framework and inside kfarm.engine.
"""

import random

from .constants import ANIMALS, CROPS, PRODUCTS

UNIT_SIMPLE_OPS = [
    "NORTH", "SOUTH", "EAST", "WEST", "PASS", "DROP",
    "WATER", "HARVEST", "FERTILIZE", "DIG",
    "BUILD_COOP", "BUILD_PASTURE", "FEED", "COLLECT_FERTILIZER", "CARE",
]
CARRYABLE_ITEMS = PRODUCTS + list(ANIMALS)


def pass_agent(obs):
    return {"farmer": ["PASS"], "hands": [], "market": []}


def random_agent(obs):
    rng = random.Random()
    farms = obs.get("farms", [])
    player = obs.get("player", 0)
    private = obs.get("private", {}) or {}
    farm = farms[player] if farms and player < len(farms) else None
    if farm is None:
        return {"farmer": ["PASS"], "hands": [], "market": []}

    farmer_ops = ["NORTH", "SOUTH", "EAST", "WEST", "WATER", "HARVEST", "PASS"]
    market = []
    seeds = private.get("seeds", {})

    affordable = [c for c in CROPS if CROPS[c]["seed"] <= farm["money"]]
    if affordable and rng.random() < 0.1:
        market.append(["BUY_SEED", rng.choice(affordable), 1])

    available_seeds = [c for c, n in seeds.items() if n > 0]
    if available_seeds and rng.random() < 0.3:
        farmer = ["PLANT", rng.choice(available_seeds)]
    else:
        farmer = [rng.choice(farmer_ops)]

    hands_actions = [[rng.choice(farmer_ops)] for _ in farm.get("hands", [])]
    return {"farmer": farmer, "hands": hands_actions, "market": market}


def starter_agent(obs):
    """Official baseline: single-tile carrot loop."""
    farms = obs.get("farms", [])
    player = obs.get("player", 0)
    private = obs.get("private", {}) or {}
    if not farms or player >= len(farms):
        return {"farmer": ["PASS"], "hands": [], "market": []}
    farm = farms[player]
    fx, fy = farm["farmer"]
    tile = farm["tiles"][fy][fx]
    day = obs.get("day", 0)
    seeds = private.get("seeds", {})
    shed = private.get("shed", {})

    market = []
    if shed.get("CARROT", 0) > 0:
        market.append(["SELL", "CARROT", shed["CARROT"]])
    if seeds.get("CARROT", 0) == 0 and farm["money"] >= CROPS["CARROT"]["seed"]:
        market.append(["BUY_SEED", "CARROT", 1])

    farmer = ["PASS"]
    if tile is None and seeds.get("CARROT", 0) > 0:
        farmer = ["PLANT", "CARROT"]
    elif isinstance(tile, dict) and tile.get("kind") == "PLANT" and tile["crop"] == "CARROT":
        age = day - tile["planted_day"]
        if age >= CROPS["CARROT"]["max_yield_day"]:
            farmer = ["HARVEST"]
        elif not tile["watered_today"]:
            farmer = ["WATER"]
    return {"farmer": farmer, "hands": [], "market": market}


def exerciser_agent(obs):
    """Deterministic chaos: exercises every engine branch. Not a good farmer."""
    step = obs.get("step", 0)
    player = obs.get("player", 0)
    rng = random.Random((step * 1_000_003) ^ (player * 7919) ^ 0xC0FFEE)
    farm = obs["farms"][player]

    def unit_op():
        r = rng.random()
        if r < 0.15:
            return ["PLANT", rng.choice(sorted(CROPS))]
        if r < 0.25:
            return ["PICKUP", rng.choice(CARRYABLE_ITEMS), rng.choice([1, 2, 5])]
        if r < 0.35:
            return ["PLACE", rng.choice(CARRYABLE_ITEMS), rng.choice([1, 2])]
        return [rng.choice(UNIT_SIMPLE_OPS)]

    market = []
    if rng.random() < 0.5:
        market.append(["BUY_SEED", rng.choice(sorted(CROPS)), rng.randint(1, 3)])
    if rng.random() < 0.15:
        market.append(["BUY_ANIMAL", rng.choice(sorted(ANIMALS)), 1])
    if rng.random() < 0.3:
        market.append(["BUY_PRODUCT", rng.choice(["WHEAT", "FERTILIZER"]), rng.randint(1, 3)])
    for _ in range(rng.randint(0, 4)):
        market.append(["SELL", rng.choice(PRODUCTS), rng.randint(1, 5)])
    if rng.random() < 0.10:
        market.append(["HIRE"])
    if rng.random() < 0.05:
        market.append(["BUY_LAND"])
    # Malformed orders: must be silent no-ops in both engines.
    if rng.random() < 0.05:
        market.append(["SELL", "WHEAT", 0])
    if rng.random() < 0.03:
        market.append(["NO_SUCH_OP"])
    if rng.random() < 0.03:
        market.append(["SELL", "GOOSE", 1])  # animals are not sellable

    return {
        "farmer": unit_op(),
        "hands": [unit_op() for _ in farm.get("hands", [])],
        "market": market,
    }


AGENTS = {
    "pass": pass_agent,
    "random": random_agent,
    "starter": starter_agent,
    "exerciser": exerciser_agent,
}

"""Observation & action specification v1.

This file is the single source of truth for the model<->env interface:
  - token feature layouts (what the network sees),
  - action head layouts (what the network outputs),
  - legality masks (what the network is allowed to output),
  - grounding (how head samples become engine action dicts).

The Rust stage-2 encoder must reproduce these tensors bit-for-bit; keep this
file free of torch so it can be fixture-tested against Rust directly.

Design decisions are logged in docs/RL_STACK.md. Head layout follows the
factored-heads design validated by Orbit Wars 1st place (independent per-entity
sampling off a shared attention trunk; no autoregressive action tokens).
"""

import numpy as np
import torch

from ..constants import ANIMALS, CROPS, LAND_PRICES, MARKET_PARAMS, PRODUCTS, SHOPS
from ..engine import _fib, _hire_cost, _is_shed_adjacent, market_price

# --------------------------------------------------------------------------
# Vocabulary
# --------------------------------------------------------------------------

CROP_LIST = list(CROPS)                      # 5, order: WHEAT CARROT TOMATO STRAWBERRY MELON
ANIMAL_LIST = list(ANIMALS)                  # 3, order: GOOSE COW SHEEP
PRODUCT_LIST = list(PRODUCTS)                # 9
CARRYABLE = PRODUCT_LIST + ANIMAL_LIST       # 12 shed/inventory item types
BUYABLE = ["WHEAT", "FERTILIZER"]            # only these have BUY_PRODUCT
SHOP_LIST = sorted(SHOPS)                    # 8, sorted to match engine's rng.choice(sorted(SHOPS))

# Unit slots per player (farmer + hired hands). The engine imposes NO hire
# limit; this is our action-space cap, and HIRE is masked once it is reached.
# Hands are cheap (fib cost: 8 hands = 54 coins/day, 12 = 376), so the cap
# should sit above what optimal play would ever want, not below.
MAX_UNITS = 20

# ---- board dims and tile kinds -------------------------------------------
# These derive from the lists above, so they belong here. torch_env used to
# own them and spec2 reached back through torch_env to get them, which is why
# spec2 could not simply be merged into spec: it made spec -> torch_env ->
# spec. torch_env now re-exports these instead.
G = 100                    # tiles per farm
P = 2                      # players
U = MAX_UNITS              # unit slots
NI = len(CARRYABLE)        # item types (12)
NP = len(PRODUCT_LIST)     # products (9)
NC = len(CROP_LIST)        # crops (5)
NA = len(ANIMAL_LIST)      # animals (3)
WHEAT, FERT = 0, 8         # indices into PRODUCT_LIST
K_LOCKED, K_EMPTY, K_WEED, K_COOP, K_PASTURE, K_PLANT = 0, 1, 2, 3, 4, 5
MAX_HANDS = MAX_UNITS - 1

# Unit-op head vocabulary (44) -- frozen v1, do not reorder.
OP_MOVES = ["NORTH", "SOUTH", "EAST", "WEST"]
OP_SIMPLE = ["PASS", "DROP", "WATER", "HARVEST", "FERTILIZE", "DIG",
             "BUILD_COOP", "BUILD_PASTURE", "FEED", "COLLECT_FERTILIZER", "CARE"]
OP_PASS = 4                                             # index of PASS
_PLANT0 = 15                                            # PLANT + crop
_PICKUP0 = _PLANT0 + len(CROP_LIST)                     # 20: PICKUP + item
_PLACE0 = _PICKUP0 + len(CARRYABLE)                     # 32: PLACE + item
# GOTO: walk ONE tile along the shortest path toward the tile chosen by the
# unit_target head. Appended LAST so every pre-existing op index is unchanged
# (the BC label inverter and old checkpoints depend on those positions).
# Rationale: every crop op acts on the tile the unit already occupies, so crop
# farming needs no navigation — but animal upkeep must RETURN to one specific
# tile daily (units teleport home each night), which under 4 single-step moves
# is a random walk to a point target. Measured: policies buy animals (3.8/game)
# and build coops (2.5/game) but NEVER transport one. OWL solved the same
# problem by having actions name a TARGET ENTITY and letting the engine
# compute the launch ray, rather than emitting raw angles.
_GOTO = _PLACE0 + len(CARRYABLE)                        # 44
N_OPS = _GOTO + 1                                       # 45

# Every quantity is an EXACT count on the 0..100 grid, parameterized as a
# truncated discretized logistic mixture (Orbit Wars fleet-size pattern; the
# 1st-place solution metered exact ship counts, not buckets). 100 is a
# structural cap, not a tuned one: shed capacity bounds every single-turn
# transfer at <=100 in both directions (PICKUP by stock, PLACE by free room,
# purchases by shed room), so the grid covers the whole achievable range.
# The engine clamps sampled counts above the reachable amount.
SELL_MAX = 100            # shed capacity; shared grid size for all count heads

# unit_qty: exact n for PICKUP/PLACE (the only ops with a count argument);
# n=0 grounds to a no-op, n>=available means "everything reachable this turn".
QTY_MAX = SELL_MAX
N_QTY = QTY_MAX + 1
# Market purchase heads (BUY_PRODUCT / BUY_SEED / BUY_ANIMAL): exact count.
# Deliberately NO money-based truncation: sells execute first in the order
# queue, so purchases may be funded by the same turn's revenue; the engine
# stops unaffordable orders mid-execution.
# buy/buy_animal intake is engine-capped by shed room (<=100/turn); the seed
# pool alone is UNCAPPED, so buy_seed gets its own wider grid — 1000 seeds of
# the cheapest crop is 10k coins, past anything a game bankroll can execute.
SEED_MAX = 1000
N_BUY = SELL_MAX + 1
N_BUY_SEED = SEED_MAX + 1
N_BUY_ANIMAL = SELL_MAX + 1
# Hire head: exact hires this turn; 10 = the engine's market-order cap, the
# only per-turn bound it imposes. Mask is structural (hands cap) only.
N_HIRE = 11               # 0..10
# Land head: exact BUY_LAND orders this turn; only 3 quadrants ever exist.
N_LAND = 4                # 0..3

# --------------------------------------------------------------------------
# Token feature channels
# --------------------------------------------------------------------------

# Tile token: one per board cell, own farm and opponent farm use the same
# schema (C_TILE); "own" perspective flags differ only via which farm is
# encoded. tiles are flattened row-major: token i = (y=i//10, x=i%10).
C_TILE = (
    5            # kind one-hot: locked, empty, weed, coop, pasture (plant/animal below)
    + len(CROP_LIST)     # crop one-hot (0 if no plant)
    + len(ANIMAL_LIST)   # animal one-hot (0 if no animal)
    + 14         # scalars s+0..s+13: age, yield, watered/fed, consec, fert_left,
                 # decay_started, decay_time, cared, fert_avail, care_bonus,
                 # shed_access, n_units_here, x, y
)
# dual-scale seed pool: log(ref 10) resolves the 0-20 planting-logistics
# regime, linear /SEED_MAX resolves the 20-1000 inventory regime (bulk seed
# orders are expressible, so buy_seed needs pool-size feedback at the top)
C_PRODUCT = 11
C_UNIT = 6 + len(CARRYABLE)
C_GLOBAL = 22 + len(SHOP_LIST) + len(CROP_LIST)

N_TILE_TOKENS = 100      # per farm; boardSize fixed at 10 for v1
N_PRODUCT_TOKENS = len(PRODUCT_LIST)
# Position id reserved for inactive unit slots. Without it, padding units were
# clamped to tile 0 and shared the top-left corner's position embedding with
# real units standing there — a needless alias. Position tables are sized
# N_TILE_TOKENS + 1 and only padding ever looks up this row.
NULL_POS = N_TILE_TOKENS

OBS_SPEC = {
    "tiles_self": (N_TILE_TOKENS, C_TILE),
    "tiles_opp": (N_TILE_TOKENS, C_TILE),
    "products": (N_PRODUCT_TOKENS, C_PRODUCT),
    "units": (MAX_UNITS, C_UNIT),
    "globals": (C_GLOBAL,),
    "unit_active": (MAX_UNITS,),          # bool: slot exists this turn
    "unit_tile": (MAX_UNITS,),            # int: tile index the unit stands on (for pos-emb)
}

# Mixture heads (unit_qty/sell/buy/buy_seed/buy_animal) need no bool masks —
# truncation happens on the count grid (`sell_upper` for sell; static 100
# elsewhere). Only the categorical heads keep legality masks, and those are
# STRUCTURAL only (never money-gated: same-turn sell revenue may fund them).
MASK_SPEC = {
    "unit_op": (MAX_UNITS, N_OPS),
    # legality only (OWL's lesson: masking merely-unwise choices made their
    # model worse): every tile is a legal destination except the current one.
    "unit_target": (MAX_UNITS, N_TILE_TOKENS),
    "sell_upper": (N_PRODUCT_TOKENS,),          # int32 shed stock; sell truncation
    "hire": (N_HIRE,),
    "land": (N_LAND,),
}

ACTION_SPEC = {
    "unit_op": MAX_UNITS,     # int in [0, N_OPS)
    "unit_target": MAX_UNITS, # int in [0, N_TILE_TOKENS): GOTO destination
    "unit_qty": MAX_UNITS,    # exact count in [0, QTY_MAX]
    "sell": N_PRODUCT_TOKENS, # exact count in [0, SELL_MAX]
    "buy": len(BUYABLE),      # exact count in [0, 100]
    "buy_seed": len(CROP_LIST),     # exact count in [0, SEED_MAX]
    "buy_animal": len(ANIMAL_LIST), # exact count in [0, 100]
    "hire": 1,                # int in [0, N_HIRE)
    "land": 1,                # int in [0, N_LAND)
}

# Normalization constants (documented in docs/RL_STACK.md).
_MONEY_SCALE = 5000.0
_DAYS = 30.0
# max town absorption for one product: 8 single-product shops (2x rate)
# x 6 ticks/day + town centre 1/day. Must match torch_obs.MAX_TOWN_DEMAND.
MAX_TOWN_DEMAND = 8 * 12.0 + 1.0     # 97


def _money_feat(m):
    return float(np.log1p(max(m, 0.0)) / np.log1p(_MONEY_SCALE))


def _log_feat(x, ref):
    """Mirror of torch_obs._log_feat (must stay identical: parity-compared)."""
    return float(np.log1p(max(x, 0.0)) / np.log1p(ref))


# --------------------------------------------------------------------------
# Observation encoding
# --------------------------------------------------------------------------


def _encode_farm_tiles(farm, out, day):
    """Fill out[100, C_TILE] for one farm."""
    tiles = farm["tiles"]
    i = 0
    for y in range(10):
        row = tiles[y]
        for x in range(10):
            t = row[x]
            f = out[i]
            # kind one-hot
            if t == "LOCKED":
                f[0] = 1.0
            elif t is None:
                f[1] = 1.0
            else:
                kind = t.get("kind")
                if kind == "WEED":
                    f[2] = 1.0
                elif kind == "COOP":
                    f[3] = 1.0
                    if "animal" not in t:
                        pass
                elif kind == "PASTURE":
                    f[4] = 1.0
                if kind == "PLANT":
                    f[5 + CROP_LIST.index(t["crop"])] = 1.0
                    s = 13
                    age = day - t["planted_day"]
                    f[s + 0] = age / _DAYS
                    # normalized by THIS crop's own cap: 1.0 == "full, harvest"
                    f[s + 1] = t["yield_units"] / CROPS[t["crop"]]["max_yield"]
                    f[s + 2] = 1.0 if t["watered_today"] else 0.0
                    f[s + 3] = min(t["consecutive_unwatered"], 2) / 2.0
                    fert_left = t.get("fertilized_until_day", -1) - day
                    f[s + 4] = max(fert_left + 1, 0) / 3.0
                    mls = t["max_lifespan_step"]
                    if mls >= 0:
                        f[s + 5] = 1.0
                        f[s + 6] = np.clip((mls - (day * 24.0)) / 720.0, -1.0, 1.0)
                elif isinstance(t, dict) and "animal" in t:
                    f[5 + len(CROP_LIST) + ANIMAL_LIST.index(t["animal"])] = 1.0
                    s = 13
                    f[s + 0] = (day - t["placed_day"]) / _DAYS
                    f[s + 1] = t["yield_units"] / ANIMALS[t["animal"]]["max_held"]
                    f[s + 2] = 1.0 if t["fed_today"] else 0.0
                    f[s + 3] = min(t["consecutive_unfed"], 2) / 2.0
                    f[s + 7] = 1.0 if t["cared_today"] else 0.0
                    f[s + 8] = 1.0 if t["fertilizer_available"] else 0.0
                    f[s + 9] = t.get("pending_care_bonus", 0) / 6.0
            # geometry (last 2 scalar channels)
            f[C_TILE - 2] = x / 9.0
            f[C_TILE - 1] = y / 9.0
            # shed access flag (channel 13+10=23): set below via index math
            if _is_shed_adjacent((x, y), 10):
                f[13 + 10] = 1.0
            i += 1


def _town_demand_per_day(town):
    """Units/day the town removes from the market, per product (engineered feature)."""
    demand = {p: 1.0 for p in PRODUCT_LIST}          # town center: 1/day each
    demand["FERTILIZER"] = 0.0
    for shop in town.get("unlocked_shops", []):
        products = SHOPS[shop]
        mult = 2 if len(products) == 1 else 1
        for p in products:
            demand[p] += mult * (24.0 / 4.0)         # each instance: every 4 turns
    return demand


def encode_obs(engine, player):
    """Encode one seat's observation into the OBS_SPEC arrays (float32/bool/int32)."""
    opp = 1 - player
    me = engine.farms[player]
    other = engine.farms[opp]
    private = engine.privates[player]
    day = engine.day

    obs = {
        "tiles_self": np.zeros(OBS_SPEC["tiles_self"], dtype=np.float32),
        "tiles_opp": np.zeros(OBS_SPEC["tiles_opp"], dtype=np.float32),
        "products": np.zeros(OBS_SPEC["products"], dtype=np.float32),
        "units": np.zeros(OBS_SPEC["units"], dtype=np.float32),
        "globals": np.zeros(OBS_SPEC["globals"], dtype=np.float32),
        "unit_active": np.zeros(MAX_UNITS, dtype=bool),
        "unit_tile": np.full(MAX_UNITS, NULL_POS, dtype=np.int32),
    }

    _encode_farm_tiles(me, obs["tiles_self"], day)
    _encode_farm_tiles(other, obs["tiles_opp"], day)

    # unit occupancy on own tiles (channel 13+11 = 24)
    positions = [me["farmer"]] + list(me["hands"])
    for pos in positions[:MAX_UNITS]:
        obs["tiles_self"][pos[1] * 10 + pos[0]][13 + 11] += 1.0 / MAX_UNITS

    # products
    demand = _town_demand_per_day(engine.town)
    shed = private["shed"]
    seeds = private["seeds"]
    params = engine.market.get("params")
    for j, p in enumerate(PRODUCT_LIST):
        f = obs["products"][j]
        inv = engine.market["inventory"][p]
        price = engine.market["prices"][p]
        base = (params or MARKET_PARAMS)[p]["base"]
        T = (params or MARKET_PARAMS)[p]["T"]
        f[0] = price / base
        f[1] = np.clip((10000 - inv) / T, -3.0, 3.0)
        f[2] = shed.get(p, 0) / 100.0
        f[3] = _money_feat(price)
        f[4] = base / 250.0
        f[5] = 1.0 if p in BUYABLE else 0.0
        f[6] = demand[p] / MAX_TOWN_DEMAND
        if p in CROPS:
            f[7] = _log_feat(seeds.get(p, 0), 10.0)
            f[8] = CROPS[p]["seed"] / 100.0
            f[10] = seeds.get(p, 0) / SEED_MAX
        # marginal revenue proxy: price after selling current stock
        stock = shed.get(p, 0)
        if stock > 0:
            f[9] = market_price(p, inv + stock, params) / base

    # units
    invs = private["inventories"]
    for u, pos in enumerate(positions[:MAX_UNITS]):
        f = obs["units"][u]
        obs["unit_active"][u] = True
        obs["unit_tile"][u] = pos[1] * 10 + pos[0]
        f[0] = pos[0] / 9.0
        f[1] = pos[1] / 9.0
        f[2] = 1.0 if u == 0 else 0.0
        f[3] = 1.0 if _is_shed_adjacent(pos, 10) else 0.0
        inv = invs[u] if u < len(invs) else {}
        total = sum(inv.values())
        f[4] = _log_feat(total, 20.0)
        f[5] = u / MAX_UNITS
        for k, item in enumerate(CARRYABLE):
            f[6 + k] = _log_feat(inv.get(item, 0), 10.0)

    # globals
    g = obs["globals"]
    g[0] = engine.day / _DAYS
    g[1] = engine.hour / 24.0
    g[2] = np.sin(2 * np.pi * engine.hour / 24.0)
    g[3] = np.cos(2 * np.pi * engine.hour / 24.0)
    g[4] = engine.t / 720.0
    g[5] = _money_feat(me["money"])
    g[6] = _money_feat(other["money"])
    _diff = me["money"] - other["money"]
    g[7] = float(np.sign(_diff)) * _log_feat(abs(_diff), _MONEY_SCALE)
    g[8] = len(me["unlocked_quadrants"]) / 4.0
    g[9] = len(other["unlocked_quadrants"]) / 4.0
    n_extra = len(me["unlocked_quadrants"]) - 1
    g[10] = (LAND_PRICES[n_extra] / 4000.0) if n_extra < len(LAND_PRICES) else 0.0
    g[11] = me["hires_today"] / MAX_HANDS
    g[12] = _log_feat(_hire_cost(me["hires_today"], engine.hire_mult), 100.0)
    g[13] = len(me["hands"]) / MAX_HANDS
    g[14] = len(other["hands"]) / MAX_HANDS
    shed_total = sum(shed.values())
    g[15] = shed_total / 100.0
    g[16] = (100 - shed_total) / 100.0
    g[17] = other["hires_today"] / MAX_HANDS
    g[18] = 1.0 if player == 0 else 0.0
    g[19] = _log_feat(sum(seeds.values()), 20.0)
    g[20] = len(engine.town["unlocked_shops"]) / 8.0
    g[21] = (engine.episode_steps - 1 - engine.t) / 720.0     # turns remaining
    for k, shop in enumerate(SHOP_LIST):
        g[22 + k] = engine.town["unlocked_shops"].count(shop) / 8.0
    for k, c in enumerate(CROP_LIST):
        g[22 + len(SHOP_LIST) + k] = _log_feat(seeds.get(c, 0), 10.0)

    return obs


# --------------------------------------------------------------------------
# Legality masks
# --------------------------------------------------------------------------


def _unit_op_mask(engine, farm, private, u, pos):
    """Exact legality for one unit, mirroring engine._apply_unit_action guards."""
    m = np.zeros(N_OPS, dtype=bool)
    x, y = pos
    inv = private["inventories"][u] if u < len(private["inventories"]) else {}
    tile = farm["tiles"][y][x]
    day = engine.t // engine.turns_per_day
    shed_adj = _is_shed_adjacent((x, y), 10)
    shed_room = getattr(engine, "shed_capacity", 100) - sum(private["shed"].values())

    # moves: legal iff in bounds (off-board move is a wasted turn, mask it)
    if y > 0: m[0] = True
    if y < 9: m[1] = True
    if x < 9: m[2] = True
    if x > 0: m[3] = True
    m[OP_PASS] = True
    if shed_adj and inv and shed_room > 0:
        m[5] = True                                            # DROP (full shed destroys goods)
    is_plant = isinstance(tile, dict) and tile.get("kind") == "PLANT"
    is_animal = isinstance(tile, dict) and "animal" in tile
    unlocked = tile != "LOCKED"
    if is_plant and not tile["watered_today"]:
        m[6] = True                                            # WATER
    if isinstance(tile, dict) and tile.get("yield_units", 0) > 0:
        if is_plant:
            if day - tile["planted_day"] >= CROPS[tile["crop"]]["first_yield_day"]:
                m[7] = True                                    # HARVEST plant
        elif is_animal:
            m[7] = True                                        # HARVEST animal
    if is_plant and inv.get("FERTILIZER", 0) > 0:
        m[8] = True                                            # FERTILIZE
    if unlocked and tile is not None and not is_animal:
        m[9] = True                                            # DIG (plant/weed/empty structure)
    if unlocked and tile is None:
        m[10] = True                                           # BUILD_COOP
        m[11] = True                                           # BUILD_PASTURE
    if is_animal and not tile["fed_today"] and inv.get("WHEAT", 0) > 0:
        m[12] = True                                           # FEED
    if is_animal and tile["fertilizer_available"]:
        m[13] = True                                           # COLLECT_FERTILIZER
    if is_animal and not tile["cared_today"]:
        m[14] = True                                           # CARE
    if unlocked and tile is None:
        for c, crop in enumerate(CROP_LIST):
            if private["seeds"].get(crop, 0) > 0:
                m[_PLANT0 + c] = True                          # PLANT
    if shed_adj:
        for k, item in enumerate(CARRYABLE):
            if private["shed"].get(item, 0) > 0:
                m[_PICKUP0 + k] = True                         # PICKUP
    for k, item in enumerate(CARRYABLE):
        if inv.get(item, 0) <= 0:
            continue
        can_place_animal = (
            item in ANIMALS
            and isinstance(tile, dict)
            and tile.get("kind") == ANIMALS[item]["structure"]
            and "animal" not in tile
        )
        can_shed_drop = shed_adj and shed_room > 0            # engine no-op at room 0
        if can_place_animal or can_shed_drop:
            m[_PLACE0 + k] = True                              # PLACE
    return m


def compute_masks(engine, player):
    me = engine.farms[player]
    private = engine.privates[player]
    masks = {
        "unit_op": np.zeros(MASK_SPEC["unit_op"], dtype=bool),
        "unit_target": np.zeros(MASK_SPEC["unit_target"], dtype=bool),
        "sell_upper": np.zeros(MASK_SPEC["sell_upper"], dtype=np.int32),
        "hire": np.zeros(MASK_SPEC["hire"], dtype=bool),
        "land": np.zeros(MASK_SPEC["land"], dtype=bool),
    }
    positions = [me["farmer"]] + list(me["hands"])
    for u, pos in enumerate(positions[:MAX_UNITS]):
        masks["unit_op"][u] = _unit_op_mask(engine, me, private, u, pos)
        # GOTO always legal; destination = any tile but the current one
        masks["unit_op"][u][_GOTO] = True
        masks["unit_target"][u] = True
        masks["unit_target"][u][int(pos[1]) * 10 + int(pos[0])] = False
    # inactive slots: PASS only (keeps the categorical well-defined; loss-masked anyway)
    for u in range(len(positions), MAX_UNITS):
        masks["unit_op"][u][OP_PASS] = True

    shed = private["shed"]
    for j, p in enumerate(PRODUCT_LIST):
        masks["sell_upper"][j] = shed.get(p, 0)
    # hire/land: STRUCTURAL bounds only (no money gate: same-turn sell revenue
    # may fund them; the engine no-ops what stays unaffordable at execution)
    masks["hire"][0] = True
    for k in range(1, N_HIRE):
        masks["hire"][k] = len(me["hands"]) + k <= MAX_HANDS
    masks["land"][0] = True
    remaining = 4 - len(me["unlocked_quadrants"])
    for k in range(1, N_LAND):
        masks["land"][k] = k <= remaining
    return masks


# --------------------------------------------------------------------------
# Grounding: head samples -> engine action dict
# --------------------------------------------------------------------------


def goto_step(pos, target):
    """One greedy Manhattan step from `pos` toward `target` (tile indices).

    Movement is bounded only by the board edge (units cross LOCKED tiles), so
    this greedy step is the true shortest path. Shared by the torch env and the
    deploy grounding so a GOTO turn emits EXACTLY the directional order the
    engine would have received from the equivalent manual move.
    Returns a move name, or None when already there.
    """
    x, y = pos % 10, pos // 10
    tx, ty = target % 10, target // 10
    if ty != y:
        return "SOUTH" if ty > y else "NORTH"
    if tx != x:
        return "EAST" if tx > x else "WEST"
    return None


def _op_to_engine(op_idx, qty, pos=None, target=None):
    if op_idx == _GOTO:
        if pos is None or target is None:
            return ["PASS"]
        step = goto_step(int(pos), int(target))
        return [step] if step is not None else ["PASS"]
    if op_idx < 4:
        return [OP_MOVES[op_idx]]
    if op_idx < 15:
        return [OP_SIMPLE[op_idx - 4]]
    if op_idx < _PICKUP0:
        return ["PLANT", CROP_LIST[op_idx - _PLANT0]]
    n = int(qty)                       # exact count; engine clamps to available
    if op_idx < _PLACE0:
        return ["PICKUP", CARRYABLE[op_idx - _PICKUP0], n]
    return ["PLACE", CARRYABLE[op_idx - _PLACE0], n]


def qty_used(op_idx):
    """The qty head's sample only affects grounding for PICKUP/PLACE ops."""
    return op_idx >= _PICKUP0


def sell_counts_from_action(sell_act, stocks):
    """Sell count samples -> integer counts, clamped to stock."""
    return [max(0, min(int(sell_act[j]), int(stocks[j])))
            for j in range(N_PRODUCT_TOKENS)]


def _unit_tile(farm, u):
    """Tile index of unit slot u (0 = farmer, then hands), or None."""
    if u == 0:
        xy = farm["farmer"]
    else:
        hands = farm.get("hands", [])
        if u - 1 >= len(hands):
            return None
        xy = hands[u - 1]
    return int(xy[1]) * 10 + int(xy[0])


def ground_actions(engine, player, act):
    """act: dict of head-native samples per ACTION_SPEC. Returns engine action dict.

    Deconfliction: PLANT demand above the seed pool would make the engine
    cancel ALL of that crop's plants (atomic rule); excess planters (later
    slots) are downgraded to PASS here instead.
    Market order assembly under the engine's 10-order cap: strategic orders
    (LAND, HIREs, animals, seeds, buys — few, cheap, time-sensitive) are
    guaranteed slots; SELLs fill the REMAINING room by descending revenue.
    Execution order still puts sells first so their revenue funds the
    purchases behind them. (The old sells-first truncation silently dropped
    every hire/land order on any full-shed turn.)
    """
    me = engine.farms[player]
    private = engine.privates[player]
    n_units = 1 + len(me["hands"])

    plant_budget = dict(private["seeds"])
    unit_ops = []
    for u in range(min(n_units, MAX_UNITS)):
        op = int(act["unit_op"][u])
        if _PLANT0 <= op < _PICKUP0:
            crop = CROP_LIST[op - _PLANT0]
            if plant_budget.get(crop, 0) <= 0:
                unit_ops.append(["PASS"])
                continue
            plant_budget[crop] -= 1
        upos = _unit_tile(me, u)
        utgt = int(act["unit_target"][u]) if "unit_target" in act else None
        unit_ops.append(_op_to_engine(op, int(act["unit_qty"][u]), upos, utgt))

    stocks = [private["shed"].get(p, 0) for p in PRODUCT_LIST]
    counts = sell_counts_from_action(act["sell"], stocks)
    sells = []
    for j, p in enumerate(PRODUCT_LIST):
        if counts[j] > 0:
            revenue = counts[j] * engine.market["prices"][p]
            sells.append((revenue, ["SELL", p, counts[j]]))
    sells.sort(key=lambda t: -t[0])

    # strategic queue, priority order (survival AND execution): land first —
    # most important gets the slot and the first claim on cash after sells
    strategic = []
    # np.asarray(...).reshape(-1)[0]: numpy 2 forbids int() on 1-elem arrays
    land_k = int(np.asarray(act["land"]).reshape(-1)[0])
    for _ in range(land_k):
        strategic.append(["BUY_LAND"])
    hire_k = int(np.asarray(act["hire"]).reshape(-1)[0])
    for _ in range(hire_k):
        strategic.append(["HIRE"])
    for k, animal in enumerate(ANIMAL_LIST):
        amount = int(act["buy_animal"][k])
        if amount > 0:
            strategic.append(["BUY_ANIMAL", animal, amount])
    for c, crop in enumerate(CROP_LIST):
        amount = int(act["buy_seed"][c])
        if amount > 0:
            strategic.append(["BUY_SEED", crop, amount])
    for b, item in enumerate(BUYABLE):
        amount = int(act["buy"][b])
        if amount > 0:
            strategic.append(["BUY_PRODUCT", item, amount])
    strategic = strategic[:10]
    market = [o for _, o in sells][:10 - len(strategic)] + strategic

    return {"farmer": unit_ops[0], "hands": unit_ops[1:], "market": market}


def heads_used_mask(act, n_units):
    """Which head entries actually influenced the grounded action (for the loss).

    unit_op: active slots. unit_qty: active slots whose op was PICKUP/PLACE.
    sell/buy/hire/land: always used (choosing 0 is a decision).
    """
    used = {
        "unit_op": np.zeros(MAX_UNITS, dtype=bool),
        "unit_qty": np.zeros(MAX_UNITS, dtype=bool),
        "sell": np.ones(N_PRODUCT_TOKENS, dtype=bool),
        "buy": np.ones(len(BUYABLE), dtype=bool),
        "buy_seed": np.ones(len(CROP_LIST), dtype=bool),
        "buy_animal": np.ones(len(ANIMAL_LIST), dtype=bool),
        "hire": np.ones(1, dtype=bool),
        "land": np.ones(1, dtype=bool),
    }
    for u in range(min(n_units, MAX_UNITS)):
        used["unit_op"][u] = True
        used["unit_qty"][u] = qty_used(int(act["unit_op"][u]))
    return used


# ==========================================================================
# v2 ACTION SPACE (was spec.py) -- the OWL-ladder rebuild.
#
# Merged in: it was always a layer on top of this file (18 symbols) that
# translated back down to the engine-native ops above, not a replacement.
# Its original docstring:
#
# Action/observation specification v2 — the OWL-ladder rebuild.
# 
# Unit decisions are a conditioned ladder (gate -> verb -> target -> amount);
# farm decisions are gate -> amount per entity. No movement vocabulary: every
# verb carries a target tile, and grounding walks one step toward it until the
# unit stands there (intention semantics). The old primitive op space
# (spec.py / torch_env) is the EXECUTION layer: translate_actions() lowers v2
# actions onto it, so the vectorized engine, CUDA graphs, reward machinery and
# official-engine grounding all run unchanged.
# 
# Verb vocabulary (39) — index v executes as old op v + VERB0:
#   0 DROP | 1 WATER | 2 HARVEST | 3 FERTILIZE | 4 DIG | 5 BUILD_COOP
#   | 6 BUILD_PASTURE | 7 FEED | 8 COLLECT_FERTILIZER | 9 CARE
#   | 10..14 PLANT+crop | 15..26 PICKUP+item | 27..38 PLACE+item
# 
# Legality is factored (memory: [R,NV,100] + [R,U,NV] instead of
# [R,U,NV,100]):
#   tile_verb [R, NV, 100]  tile-and-player legality, "as if standing there"
#                           (position never enters: units walk)
#   unit_verb [R, U, NV]    = active & any-tile-legal & per-unit carry
#                           conditions (FEED needs carried wheat, ...)
# Target mask for a sampled verb = tile_verb gathered at that verb.
# ==========================================================================

VERB0 = 5                     # old op index of verb 0 (DROP); moves 0-3 and
                              # PASS 4 have no verb — gate and grounding own them
N_VERBS = N_OPS - 1 - VERB0          # 39 (GOTO excluded)

V_DROP = 0
V_WATER = 1
V_HARVEST = 2
V_FERTILIZE = 3
V_DIG = 4
V_BUILD_COOP = 5
V_BUILD_PASTURE = 6
V_FEED = 7
V_COLLECT_FERT = 8
V_CARE = 9
V_PLANT0 = _PLANT0 - VERB0           # 10
V_PICKUP0 = _PICKUP0 - VERB0         # 15
V_PLACE0 = _PLACE0 - VERB0           # 27

VERB_NAMES = (OP_SIMPLE[1:]                       # DROP..CARE (PASS dropped)
              + [f"PLANT_{c}" for c in CROP_LIST]
              + [f"PICKUP_{i}" for i in CARRYABLE]
              + [f"PLACE_{i}" for i in CARRYABLE])
assert len(VERB_NAMES) == N_VERBS

# amount bounds (gate owns the zero: committed amounts live in [1, upper])
AMT_MAX = SELL_MAX       # 100 structural grid for unit amounts
# v2 seed cap: 200, down from the old stack's 1000. The seed pool is
# uncapped in the engine, but audits show bulk orders in the TENS; 200
# already costs >=2k coins in one order. Shrinks the biggest update-time
# grid 5x ([R,5,201] vs [R,5,1001]). The v1 SEED_MAX (1000, the buy_seed head range) is a DIFFERENT number and
# is untouched -- hence the distinct name.
SEED_AMT_MAX = 200

# ------------------------------------------------------------ store specs
# Row-shaped tensors the RolloutBuffer must persist per step.

ACTION_SPEC2 = {
    "unit_gate": (U,),            # 0 pass | 1 act
    "unit_verb": (U,),            # [0, N_VERBS)
    "unit_target": (U,),          # tile index [0, 100)
    "unit_amount": (U,),          # [1, upper]; only PICKUP/PLACE consume it
    "sell_gate": (NP,), "sell_amount": (NP,),
    "buy_gate": (len(BUYABLE),), "buy_amount": (len(BUYABLE),),
    "seed_gate": (NC,), "seed_amount": (NC,),
    "animal_gate": (NA,), "animal_amount": (NA,),
    "hire": (1,), "land_stage": (1,),
}

# dtype: bool unless listed (long)
MASK_SPEC2 = {
    "tile_verb": (N_VERBS, N_TILE_TOKENS),
    "unit_verb": (U, N_VERBS),
    "sell_upper": (NP,),                       # long: shed stock
    "shed_stock": (NI,),                       # long: PICKUP uppers
    "carried": (U, NI),                        # long: PLACE uppers
    "hire": (N_HIRE,),
    "land": (N_LAND,),
}
MASK_LONG_KEYS = ("sell_upper", "shed_stock", "carried")

_BUY_IDX = [PRODUCT_LIST.index(p) for p in BUYABLE]


# ------------------------------------------------------------------ masks

def compute_masks2_t(env):
    """Row-shaped v2 legality from TorchVecEnv state. Branchless tensor ops
    only (graph/compile safe)."""
    N, d = env.N, env.device
    rows = 2 * N
    day = env._day_t.view(-1, 1, 1)                      # [N,1,1] local day

    kind, crop, animal = env.kind, env.crop, env.animal   # [N,P,G]
    unlocked = kind != K_LOCKED
    is_plant = kind == K_PLANT
    is_anim = animal > 0
    is_empty = kind == K_EMPTY
    shed_tile = env.is_shed_tile.view(1, 1, G)            # [1,1,G]

    # shed room: PLACE-into-shed is an engine no-op at room 0 and DROP then
    # DESTROYS the carried goods (official _apply_unit_action), so neither is
    # a legal use of a turn. Measured before the mask (2026-09-05): a unit
    # spent five consecutive turns placing wool into a full shed.
    room_ok = (env.shed.sum(-1) < env.shed_capacity).unsqueeze(-1)   # [N,P,1]
    if not getattr(env, "mask_shed_room", True):
        # the pre-cleanup rule: DROP/PLACE into a FULL shed stays legal (the
        # engine accepts it and discards the overflow). NOTE: this switch was
        # first wired into torch_obs.compute_masks_t (2026-09-20), which the
        # v2 obs mode does not use, so the drop_cap/drop_nocap arms ran with
        # the forbidding mask after all.
        room_ok = torch.ones_like(room_ok)
    tv = torch.zeros(N, P, N_VERBS, G, dtype=torch.bool, device=d)
    tv[:, :, V_DROP] = shed_tile.expand(N, P, G) & room_ok
    tv[:, :, V_WATER] = is_plant & ~env.tended
    age = day - env.day0
    first = env.c_first.gather(0, crop.clamp(0, NC - 1).reshape(-1)) \
        .reshape(N, P, G)
    tv[:, :, V_HARVEST] = (env.yieldu > 0) & (
        (is_plant & (age >= first)) | is_anim)
    tv[:, :, V_FERTILIZE] = is_plant
    tv[:, :, V_DIG] = unlocked & ~is_empty & ~is_anim
    tv[:, :, V_BUILD_COOP] = unlocked & is_empty
    tv[:, :, V_BUILD_PASTURE] = unlocked & is_empty
    tv[:, :, V_FEED] = is_anim & ~env.tended
    tv[:, :, V_COLLECT_FERT] = is_anim & env.fert_avail
    tv[:, :, V_CARE] = is_anim & ~env.cared
    for c in range(NC):
        tv[:, :, V_PLANT0 + c] = unlocked & is_empty \
            & (env.seeds[:, :, c] > 0).unsqueeze(-1)
    for i in range(NI):
        tv[:, :, V_PICKUP0 + i] = shed_tile \
            & (env.shed[:, :, i] > 0).unsqueeze(-1)
    for i in range(NP):                                   # PLACE product -> shed
        tv[:, :, V_PLACE0 + i] = shed_tile.expand(N, P, G) & room_ok
    for a in range(NA):                                   # PLACE animal
        tv[:, :, V_PLACE0 + NP + a] = \
            ((kind == env.a_kind[a]) & (animal == 0)) | (shed_tile & room_ok)

    # per-unit carry conditions (True where the verb has none)
    uv = torch.ones(N, P, U, N_VERBS, dtype=torch.bool, device=d)
    inv = env.uinv                                        # [N,P,U,NI]
    uv[..., V_DROP] = inv.sum(-1) > 0
    uv[..., V_FERTILIZE] = inv[..., FERT] > 0
    uv[..., V_FEED] = inv[..., WHEAT] > 0
    for i in range(NI):
        uv[..., V_PLACE0 + i] = inv[..., i] > 0

    active = torch.arange(U, device=d).view(1, 1, U) \
        < (1 + env.n_hands).unsqueeze(-1)                 # [N,P,U]
    unit_verb = uv & tv.any(-1).unsqueeze(2) & active.unsqueeze(-1)

    # hire/land: structural bounds only (same-turn revenue may fund)
    m_hire = torch.zeros(N, P, N_HIRE, dtype=torch.bool, device=d)
    m_hire[..., 0] = True
    for k in range(1, N_HIRE):
        m_hire[..., k] = env.n_hands + k <= MAX_HANDS
    # land is STAGED (2026-08-25): option k = "make the k-th expansion
    # purchase", legal iff exactly k quads are owned. Exactly one buy option
    # is ever live, so each option is a dedicated buy-next gate with its own
    # logit/bias — the 2nd quad (cheap, high ROI) and the 4th (the old champ
    # trimmed to ~2.2-2.6 quads) no longer share one "buy 1" parameter. Max
    # one purchase per turn; the next is available literally next turn.
    m_land = torch.zeros(N, P, N_LAND, dtype=torch.bool, device=d)
    m_land[..., 0] = True
    for k in range(1, N_LAND):
        m_land[..., k] = env.quads == k

    if not getattr(env, "legality_masks", True):
        # NO verb legality: every verb on every tile for every active unit and
        # every hire/land option open; the env and the engine no-op the
        # illegal ones. Inactive unit slots stay closed (padding, not units).
        tv = torch.ones_like(tv)
        unit_verb = active.unsqueeze(-1).expand_as(unit_verb).clone()
        m_hire.fill_(True)
        m_land.fill_(True)

    # clone: shed views are mutated in place by step()
    return {
        "tile_verb": tv.reshape(rows, N_VERBS, G),
        "unit_verb": unit_verb.reshape(rows, U, N_VERBS),
        "sell_upper": env.shed[:, :, :NP].reshape(rows, NP).clone(),
        "shed_stock": env.shed.reshape(rows, NI).clone(),
        "carried": env.uinv.reshape(rows, U, NI).clone(),
        "hire": m_hire.reshape(rows, N_HIRE),
        "land": m_land.reshape(rows, N_LAND),
    }


def encode_joint_masks2(env):
    from .net import encode_joint
    return encode_joint(env), compute_masks2_t(env)


# ------------------------------------------------------------ amount uppers

def unit_amount_bounds(verb, masks):
    """(lo, hi) [R, U] for the sampled/stored verbs. Non-count verbs get a
    dummy [1, 1] support (their amount is never used or credited)."""
    R = verb.shape[0]
    d = verb.device
    is_pick = (verb >= V_PICKUP0) & (verb < V_PLACE0)
    is_place = verb >= V_PLACE0
    item = torch.where(is_pick, verb - V_PICKUP0,
                       (verb - V_PLACE0).clamp(min=0)).clamp(0, NI - 1)
    shed_i = masks["shed_stock"].gather(1, item)                  # [R,U]
    carr_i = masks["carried"].gather(2, item.unsqueeze(-1)).squeeze(-1)
    hi = torch.where(is_pick, shed_i,
                     torch.where(is_place, carr_i, torch.ones_like(shed_i)))
    hi = hi.clamp(min=1).long()
    lo = torch.ones_like(hi)
    return lo, hi


FARM_HEADS = ("sell", "buy", "seed", "animal")


def farm_amount_bounds(masks):
    """(lo, hi) per farm head, row-shaped. Committed amounts are >= 1; the
    gate owns zero. buy/seed/animal keep structural caps (the engine clamps;
    same-turn sell revenue may fund)."""
    R = masks["sell_upper"].shape[0]
    d = masks["sell_upper"].device
    one = lambda n: torch.ones(R, n, dtype=torch.long, device=d)
    full = lambda n, v: torch.full((R, n), v, dtype=torch.long, device=d)
    return {
        "sell": (one(NP), masks["sell_upper"].clamp(min=1)),
        "buy": (one(len(_BUY_IDX)), full(len(_BUY_IDX), AMT_MAX)),
        "seed": (one(NC), full(NC, SEED_AMT_MAX)),
        "animal": (one(NA), full(NA, AMT_MAX)),
    }


# ------------------------------------------------------------- translation

def translate_actions(actions, unit_tile):
    """v2 actions + unit tiles [R, U] -> old head-native dict for
    TorchVecEnv.step / ground_actions.

    Intention grounding: pass -> PASS; standing on target -> verb's old op;
    otherwise -> GOTO (torch_env walks one greedy step; deploy grounding
    emits the same directional order).
    """
    gate = actions["unit_gate"]
    verb = actions["unit_verb"]
    tgt = actions["unit_target"]
    on_target = unit_tile == tgt
    op = torch.where(gate > 0,
                     torch.where(on_target, verb + VERB0,
                                 torch.full_like(verb, _GOTO)),
                     torch.full_like(verb, OP_PASS))
    sell = actions["sell_gate"] * actions["sell_amount"]
    buy = actions["buy_gate"] * actions["buy_amount"]
    seed = actions["seed_gate"] * actions["seed_amount"]
    anim = actions["animal_gate"] * actions["animal_amount"]
    return {
        "unit_op": op.long(),
        "unit_target": tgt.long(),
        "unit_qty": actions["unit_amount"].long(),
        "sell": sell.long(), "buy": buy.long(),
        "buy_seed": seed.long(), "buy_animal": anim.long(),
        "hire": actions["hire"].long(),
        # staged choice -> executable count: any live stage = one BUY_LAND
        # order. Key "land" is the old engine-native name; the buffer stores
        # the native choice under "land_stage" (act() merges this dict OVER
        # the native one, so the names must differ).
        "land": (actions["land_stage"] > 0).long(),
    }

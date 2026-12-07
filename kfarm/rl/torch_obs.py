"""Vectorized observation + mask encoding for TorchVecEnv.

Tensor port of spec.encode_obs / spec.compute_masks — channel layout must
match exactly (the parity driver compares against the numpy encoder with
atol=1e-5; masks and sell_upper compare exactly).

Rows: [2N], row = 2*env + seat. All outputs live on the env's device.
"""

import math

import torch

from . import spec
from .torch_env import (
    G, P, U, NI, NP, NC, NA, WHEAT, FERT,
    K_LOCKED, K_EMPTY, K_WEED, K_COOP, K_PASTURE, K_PLANT, SHED_TILES,
)

_LOG_MONEY = math.log1p(5000.0)


def _money_feat(x):
    return torch.log1p(x.clamp(min=0)) / _LOG_MONEY


# max town absorption for one product: 8 single-product shops (2x rate)
# x 6 ticks/day + town centre 1/day. Kept linear so it is dimensionally
# comparable to the linear stock/production features.
MAX_TOWN_DEMAND = 8 * 12.0 + 1.0     # 97


def _log_feat(x, ref):
    """Log-compress a feature with no engine-enforced upper bound.

    Unit inventories, seed stocks and town demand are all uncapped (a unit may
    carry the shed's whole contents; seeds ignore the shed cap; 8 same-type
    shops stack their demand), so plain x/ref reached 2-6x in measured
    late-game states. The stem is Linear->GELU->Linear *before* any LayerNorm,
    so raw outliers hit dense weights directly. log1p keeps typical values in
    range while letting extremes stay ordered and finite: x=ref -> 1.0,
    x=10*ref -> ~2.2 instead of 10.
    """
    return torch.log1p(x.clamp(min=0)) / math.log1p(ref)


def tile_features(env, day):
    """Owner-intrinsic tile features [N,P,G,C_TILE] + unit occupancy [N,P,G].

    Occupancy (a public fact) is returned separately: the v1 per-seat encoder
    adds it only to the self view; the joint encoder adds it to every farm.
    """
    N, d = env.N, env.device
    C = spec.C_TILE
    f = torch.zeros(N, P, G, C, dtype=torch.float32, device=d)
    kind, crop, animal = env.kind, env.crop, env.animal
    f[..., 0] = (kind == K_LOCKED).float()
    f[..., 1] = (kind == K_EMPTY).float()
    f[..., 2] = (kind == K_WEED).float()
    f[..., 3] = (kind == K_COOP).float()
    f[..., 4] = (kind == K_PASTURE).float()
    is_plant = kind == K_PLANT
    for c in range(NC):
        f[..., 5 + c] = (is_plant & (crop == c)).float()
    for a in range(NA):
        f[..., 10 + a] = (animal == a + 1).float()
    s = 13
    is_anim = animal > 0
    occupied = is_plant | is_anim
    day = day.view(-1, 1, 1)                     # per-env local day [N,1,1]
    age = (day - env.day0).float() / 30.0
    f[..., s + 0] = torch.where(occupied, age, torch.zeros_like(age))
    # yield as a FRACTION OF THIS TILE'S OWN CAP, so 1.0 always means "full,
    # harvest now" (a global /6 made a full goose read 0.67 and a full melon
    # 1.00 despite both being capped)
    cap_crop = env.c_maxy.gather(0, crop.clamp(0, NC - 1).reshape(-1)).view_as(crop)
    cap_anim = env.a_maxheld.gather(
        0, (animal - 1).clamp(0, NA - 1).reshape(-1)).view_as(animal)
    yield_cap = torch.where(is_anim, cap_anim, cap_crop).clamp(min=1)
    f[..., s + 1] = torch.where(occupied,
                                env.yieldu.float() / yield_cap.float(),
                                f[..., s + 1])
    f[..., s + 2] = (env.tended & occupied).float()
    f[..., s + 3] = torch.where(occupied, env.consec.clamp(max=2).float() / 2.0, f[..., s + 3])
    fert_left = (env.fert_until - day + 1).clamp(min=0).float() / 3.0
    f[..., s + 4] = torch.where(is_plant, fert_left, f[..., s + 4])
    has_life = is_plant & (env.lifespan >= 0)
    f[..., s + 5] = has_life.float()
    decay_t = ((env.lifespan.float() - day * 24.0) / 720.0).clamp(-1.0, 1.0)
    f[..., s + 6] = torch.where(has_life, decay_t, f[..., s + 6])
    f[..., s + 7] = (env.cared & is_anim).float()
    f[..., s + 8] = (env.fert_avail & is_anim).float()
    f[..., s + 9] = torch.where(is_anim, env.bonus.float() / 6.0, f[..., s + 9])
    # env.is_shed_tile, not a python-list index: list indexing builds a CPU
    # index tensor whose H2D copy is illegal during CUDA-graph capture
    f[..., s + 10] = env.is_shed_tile.float().view(1, 1, G)
    xs = (torch.arange(G, device=d) % 10).float() / 9.0
    ys = (torch.arange(G, device=d) // 10).float() / 9.0
    f[..., s + 12] = xs.view(1, 1, G)
    f[..., s + 13] = ys.view(1, 1, G)

    active_u = torch.arange(U, device=d).view(1, 1, U) < (1 + env.n_hands).unsqueeze(-1)
    occ = torch.zeros(N, P, G, dtype=torch.float32, device=d)
    occ.scatter_add_(2, env.pos.clamp(min=0), active_u.float() / spec.MAX_UNITS)
    return f, occ


OCC_CHANNEL = 13 + 11  # s + 11 in the layout above


def encode_obs_masks(env):
    N, d = env.N, env.device
    rows = 2 * N
    day = env._day_t                       # device scalar (compile/graph safe)
    ck = env._clock                        # [t, day, hour, sin, cos, remaining]
    C = spec.C_TILE
    s = 13

    f, occ = tile_features(env, day)
    active_u = torch.arange(U, device=d).view(1, 1, U) < (1 + env.n_hands).unsqueeze(-1)

    # occupancy (own units) -> only on tiles_self (v1 per-seat convention)
    tiles_self = f.clone()
    tiles_self[..., OCC_CHANNEL] = occ
    own = tiles_self                                             # [N,P,G,C]
    opp = f[:, [1, 0]]                                           # opponent's farm, no occupancy
    obs_tiles_self = own.reshape(rows, G, C)
    obs_tiles_opp = opp.reshape(rows, G, C)

    # ---------------- products [rows, NP, C_PRODUCT] -----------------------
    price = env.prices()                                         # [N,NP] long
    Cp = spec.C_PRODUCT
    prod = torch.zeros(N, P, NP, Cp, dtype=torch.float32, device=d)
    base = env.m_base.float()
    prod[..., 0] = (price.float() / base).unsqueeze(1)
    prod[..., 1] = (((10_000 - env.minv).float()) / env.m_T.float()).clamp(-3, 3).unsqueeze(1)
    stock = env.shed[:, :, :NP]
    prod[..., 2] = stock.float() / 100.0
    prod[..., 3] = _money_feat(price.float()).unsqueeze(1)
    prod[..., 4] = (base / 250.0).view(1, 1, NP)
    buyable = torch.zeros(NP, device=d)
    buyable[WHEAT] = 1.0
    buyable[FERT] = 1.0
    prod[..., 5] = buyable.view(1, 1, NP)
    # town demand per day
    demand = (env.shops.float() @ env.shop_demand.float()) * (24.0 / 4.0) \
        + env.center_demand.float().view(1, NP)
    prod[..., 6] = (demand / MAX_TOWN_DEMAND).unsqueeze(1)
    seeds5 = torch.zeros(N, P, NP, device=d)
    seeds5[:, :, :NC] = _log_feat(env.seeds.float(), 10.0)
    prod[..., 7] = seeds5
    seedcost = torch.zeros(NP, device=d)
    seedcost[:NC] = env.c_seed.float() / 100.0
    prod[..., 8] = seedcost.view(1, 1, NP)
    # marginal price after dumping current stock
    dumped = env.minv.unsqueeze(1) + stock                       # [N,P,NP]
    marg = env.prices(dumped.reshape(N * P, NP)).reshape(N, P, NP).float() / base
    prod[..., 9] = torch.where(stock > 0, marg, torch.zeros_like(marg))
    # linear seed pool (dual-scale with the log channel; see spec.C_PRODUCT)
    prod[..., 10][:, :, :NC] = env.seeds.float() / spec.SEED_MAX
    obs_products = prod.reshape(rows, NP, Cp)

    # ---------------- units [rows, U, C_UNIT] ------------------------------
    Cu = spec.C_UNIT
    un = torch.zeros(N, P, U, Cu, dtype=torch.float32, device=d)
    px = (env.pos.clamp(min=0) % 10).float()
    py = (env.pos.clamp(min=0) // 10).float()
    un[..., 0] = torch.where(active_u, px / 9.0, torch.zeros_like(px))
    un[..., 1] = torch.where(active_u, py / 9.0, torch.zeros_like(py))
    un[..., 2].fill_(0.0)
    un[:, :, 0, 2] = 1.0
    shed_adj_u = env.is_shed_tile.gather(0, env.pos.clamp(min=0).reshape(-1)) \
        .reshape(N, P, U) & active_u
    un[..., 3] = shed_adj_u.float()
    total = env.uinv.sum(-1).float()
    un[..., 4] = torch.where(active_u, _log_feat(total, 20.0), torch.zeros_like(total))
    un[..., 5] = torch.where(active_u,
                             torch.arange(U, device=d).view(1, 1, U).float() / U,
                             torch.zeros(N, P, U, device=d))
    un[..., 6:6 + NI] = torch.where(active_u.unsqueeze(-1),
                                    _log_feat(env.uinv.float(), 10.0),
                                    torch.zeros_like(env.uinv, dtype=torch.float32))
    # zero features for inactive slots handled above (all where-gated)
    obs_units = un.reshape(rows, U, Cu)
    obs_unit_active = active_u.reshape(rows, U)
    # inactive slots (pos == -1) get the reserved NULL_POS row, not tile 0
    obs_unit_tile = torch.where(env.pos >= 0, env.pos,
                                torch.full_like(env.pos, spec.NULL_POS)) \
        .reshape(rows, U).long()

    # ---------------- globals [rows, C_GLOBAL] -----------------------------
    Cg = spec.C_GLOBAL
    g = torch.zeros(N, P, Cg, dtype=torch.float32, device=d)
    g[..., 0] = ck[:, 1].view(-1, 1)         # per-env local day
    g[..., 1] = ck[:, 2].view(-1, 1)
    g[..., 2] = ck[:, 3].view(-1, 1)
    g[..., 3] = ck[:, 4].view(-1, 1)
    g[..., 4] = ck[:, 0].view(-1, 1)
    money = env.money.float()
    g[..., 5] = _money_feat(money)
    g[..., 6] = _money_feat(money[:, [1, 0]])
    # signed log, not a clamp (see joint.encode_joint for the rationale)
    diff = money - money[:, [1, 0]]
    g[..., 7] = torch.sign(diff) * _log_feat(diff.abs(), 5000.0)
    g[..., 8] = env.quads.float() / 4.0
    g[..., 9] = env.quads[:, [1, 0]].float() / 4.0
    n_extra = (env.quads - 1).clamp(0, 2)
    next_cost = env.land_prices.gather(0, n_extra.reshape(-1)).reshape(N, P).float() / 4000.0
    g[..., 10] = torch.where(env.quads < 4, next_cost, torch.zeros_like(next_cost))
    g[..., 11] = env.hires_today.float() / spec.MAX_HANDS
    # next hire's cost: fib grows to ~46k, so log-scale rather than /100
    g[..., 12] = _log_feat(env.fib.gather(
        0, env.hires_today.clamp(max=env.fib.numel() - 1).reshape(-1))
        .reshape(N, P).float(), 100.0)
    g[..., 13] = env.n_hands.float() / spec.MAX_HANDS
    g[..., 14] = env.n_hands[:, [1, 0]].float() / spec.MAX_HANDS
    shed_total = env.shed.sum(-1).float()
    g[..., 15] = shed_total / 100.0
    g[..., 16] = (100.0 - shed_total) / 100.0
    g[..., 17] = env.hires_today[:, [1, 0]].float() / spec.MAX_HANDS
    g[..., 18] = torch.tensor([1.0, 0.0], device=d).view(1, P)
    g[..., 19] = _log_feat(env.seeds.sum(-1).float(), 20.0)
    g[..., 20] = env.shops.sum(-1).float().unsqueeze(1) / 8.0
    g[..., 21] = ck[:, 5].view(-1, 1)
    g[..., 22:22 + len(spec.SHOP_LIST)] = (env.shops.float() / 8.0).unsqueeze(1)
    g[..., 22 + len(spec.SHOP_LIST):] = _log_feat(env.seeds.float(), 10.0)
    obs_globals = g.reshape(rows, Cg)

    obs = {
        "tiles_self": obs_tiles_self, "tiles_opp": obs_tiles_opp,
        "products": obs_products, "units": obs_units, "globals": obs_globals,
        "unit_active": obs_unit_active, "unit_tile": obs_unit_tile,
    }
    return obs, compute_masks_t(env)


def compute_masks_t(env):
    """Row-shaped legality masks [2N, ...] from env state (arch-independent)."""
    N, d = env.N, env.device
    rows = 2 * N
    day = env._day_t
    active_u = torch.arange(U, device=d).view(1, 1, U) < (1 + env.n_hands).unsqueeze(-1)
    shed_adj_u = env.is_shed_tile.gather(0, env.pos.clamp(min=0).reshape(-1)) \
        .reshape(N, P, U) & active_u
    stock = env.shed[:, :, :NP]

    m_unit_op = torch.zeros(N, P, U, spec.N_OPS, dtype=torch.bool, device=d)
    pos = env.pos
    xs_u = pos.clamp(min=0) % 10
    ys_u = pos.clamp(min=0) // 10
    tget = lambda field: field.gather(2, pos.clamp(min=0)).reshape(N, P, U)
    kind_u = env.kind.gather(2, pos.clamp(min=0))
    crop_u = env.crop.gather(2, pos.clamp(min=0))
    animal_u = env.animal.gather(2, pos.clamp(min=0))
    tended_u = env.tended.gather(2, pos.clamp(min=0))
    cared_u = env.cared.gather(2, pos.clamp(min=0))
    favail_u = env.fert_avail.gather(2, pos.clamp(min=0))
    yield_u = env.yieldu.gather(2, pos.clamp(min=0))
    day0_u = env.day0.gather(2, pos.clamp(min=0))
    is_plant_u = kind_u == K_PLANT
    is_anim_u = animal_u > 0
    unlocked_u = kind_u != K_LOCKED
    shed_adj = shed_adj_u

    m_unit_op[..., 0] = ys_u > 0
    m_unit_op[..., 1] = ys_u < 9
    m_unit_op[..., 2] = xs_u < 9
    m_unit_op[..., 3] = xs_u > 0
    m_unit_op[..., 4].fill_(True)
    # shed room: DROP on a full shed destroys the goods and PLACE-into-shed
    # no-ops, so neither is legal at room 0 (mirrors spec._unit_op_mask)
    room_u = (env.shed.sum(-1) < env.shed_capacity).unsqueeze(-1)   # [N,P,1]
    # mask_shed_room=False restores the pre-cleanup mask, where a unit could
    # DROP into a FULL shed (the overflow was discarded). A strong policy
    # never reaches that state; a policy in training lives in it, and under
    # the new mask it must carry until the midnight auto-dump instead.
    if not getattr(env, "mask_shed_room", True):
        room_u = torch.ones_like(room_u)
    shed_room = shed_adj & room_u
    m_unit_op[..., 5] = shed_room & (env.uinv.sum(-1) > 0)
    m_unit_op[..., 6] = is_plant_u & ~tended_u
    first_u = env.c_first.gather(0, crop_u.clamp(0, NC - 1).reshape(-1)).reshape(N, P, U)
    age_u = day.view(-1, 1, 1) - day0_u          # per-env local day
    m_unit_op[..., 7] = (yield_u > 0) & (
        (is_plant_u & (age_u >= first_u)) | is_anim_u)
    m_unit_op[..., 8] = is_plant_u & (env.uinv[:, :, :, FERT] > 0)
    m_unit_op[..., 9] = unlocked_u & (kind_u != K_EMPTY) & ~is_anim_u
    m_unit_op[..., 10] = unlocked_u & (kind_u == K_EMPTY)
    m_unit_op[..., 11] = unlocked_u & (kind_u == K_EMPTY)
    m_unit_op[..., 12] = is_anim_u & ~tended_u & (env.uinv[:, :, :, WHEAT] > 0)
    m_unit_op[..., 13] = is_anim_u & favail_u
    m_unit_op[..., 14] = is_anim_u & ~cared_u
    for c in range(NC):
        m_unit_op[..., spec._PLANT0 + c] = unlocked_u & (kind_u == K_EMPTY) \
            & (env.seeds[:, :, c] > 0).unsqueeze(-1)
    for i in range(NI):
        m_unit_op[..., spec._PICKUP0 + i] = shed_adj \
            & (env.shed[:, :, i] > 0).unsqueeze(-1)
    akind = torch.zeros(NI, dtype=torch.long, device=d)
    akind[NP:] = env.a_kind
    for i in range(NI):
        has = env.uinv[:, :, :, i] > 0
        place_shed = shed_room & has
        if i >= NP:
            match = (kind_u == env.a_kind[i - NP]) & (animal_u == 0)
            m_unit_op[..., spec._PLACE0 + i] = has & (match | shed_room)
        else:
            m_unit_op[..., spec._PLACE0 + i] = place_shed
    # inactive slots: PASS only
    m_unit_op &= active_u.unsqueeze(-1)
    m_unit_op[..., 4].fill_(True)

    # GOTO is always legal for an active unit (there is always somewhere to
    # walk); the DESTINATION mask is legality-only per OWL's finding — every
    # tile except the one you are standing on. A pointless destination just
    # wastes the unit's turn, and that is the feedback that teaches it.
    m_unit_op[..., spec._GOTO] = active_u
    tile_ids = torch.arange(spec.N_TILE_TOKENS, device=d).view(1, 1, 1, -1)
    m_unit_target = active_u.unsqueeze(-1) & (tile_ids != env.pos.unsqueeze(-1))

    # clone: reshape of the shed slice is a VIEW into env.shed, which step()
    # mutates in place — returning the view corrupts stored rollout masks
    sell_upper = stock.reshape(rows, NP).clone()

    # hire/land: STRUCTURAL bounds only (no money gate: same-turn sell revenue
    # may fund them; the engine no-ops what stays unaffordable at execution)
    m_hire = torch.zeros(N, P, spec.N_HIRE, dtype=torch.bool, device=d)
    m_hire[..., 0].fill_(True)
    for k in range(1, spec.N_HIRE):
        m_hire[..., k] = env.n_hands + k <= spec.MAX_HANDS

    m_land = torch.zeros(N, P, spec.N_LAND, dtype=torch.bool, device=d)
    m_land[..., 0].fill_(True)
    remaining = 4 - env.quads
    for k in range(1, spec.N_LAND):
        m_land[..., k] = remaining >= k

    if not getattr(env, "legality_masks", True):
        # every verb on every active unit, every hire/land option: the env
        # and the engine no-op the illegal ones (inactive slots stay PASS-only,
        # they are padding, not units)
        m_unit_op = active_u.unsqueeze(-1).expand(N, P, U, spec.N_OPS).clone()
        m_unit_op[..., 4] = True
        m_hire.fill_(True)
        m_land.fill_(True)

    return {
        "unit_op": m_unit_op.reshape(rows, U, spec.N_OPS),
        "unit_target": m_unit_target.reshape(rows, U, spec.N_TILE_TOKENS),
        "sell_upper": sell_upper,
        "hire": m_hire.reshape(rows, spec.N_HIRE),
        "land": m_land.reshape(rows, spec.N_LAND),
    }

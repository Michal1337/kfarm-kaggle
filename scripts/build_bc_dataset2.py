"""Kaggle ladder episode JSONs -> v2 BC training shards (obs v3).

Per episode, two passes:
  1. labels from the JSON alone (positions, quads and orders are all public):
     invert the recorded engine orders to v1 head labels, lift to v2
     OWL-ladder labels (lookahead intention recovery, never across midnight),
     and derive the obs v3 last-intent memory each seat would have carried.
  2. hydrate BOTH seats' official observations into a 1-env TorchVecEnv
     (identity slots), write the intent memory into the env, and take the
     observation through env._observe() -- which runs the opponent-holdings
     tracker between consecutive hydrations exactly as the deploy agent
     does -- then encode masks and LEGALIZE the labels against them.

Legalisation never invents an "idle" label. A unit whose intent cannot be
expressed at t (illegal verb/target now, or a walk with no recoverable
intent) keeps the expert's gate label and is taken OUT of the loss through
unit_loss_mask. Sells: an over-order on a stocked product becomes "sell all"
(the engine's own semantics); a sell that only executes because a unit DROPs/
PLACEs the product into the shed this same turn is taken out of the loss
through sell_loss_mask; a probe order on an empty shed stays gate 0 (the
engine no-ops it).

Input: kaggle daily-dataset episode JSONs ({id}.json with info/rewards/
steps). Action-time convention: steps[t+1][p]["action"] was produced
from steps[t][p]["observation"].

Shard per episode:
  {obs: {k: [T,2,...] f16 (int keys i64, unit_active bool)},
   masks: {k: [T,2,...]}, unit_active: [T,2,U],
   unit_loss_mask: [T,2,U] bool, sell_loss_mask: [T,2,NP] bool,
   labels: {k: [T,2,...] i64},
   meta: {teams, rewards, T, episode_id, obs_version: 3, winner}}

Usage: python scripts/build_bc_dataset2.py --episodes <dir> --out <dir>
           [--min-money 0] [--limit 0] [--max-steps 0]
min-money skips episodes where NEITHER seat banked that much (build-time
coarse filter; per-seat clone selection happens in bc_train2).
"""

import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch

from kfarm.rl import spec
from kfarm.rl.bc_lift import (intent_memory, invert_action,
                              lift_episode_units, lift_farm)
from kfarm.rl.torch_env import (TorchVecEnv, K_COOP, K_EMPTY, K_LOCKED,
                                K_PASTURE, K_PLANT, K_WEED)

U = spec.MAX_UNITS
NP = len(spec.PRODUCT_LIST)
DROP_OP = spec.VERB0 + spec.V_DROP
UNIT_LABEL_KEYS = ("unit_gate", "unit_verb", "unit_target", "unit_amount")
OBS_INT_KEYS = ("unit_tile", "unit_last_verb")
OBS_BOOL_KEYS = ("unit_active",)
OBS_VERSION = 3


def _tile_idx(xy):
    return int(xy[1]) * 10 + int(xy[0])


def _unit_positions(farm):
    """[U] tile index per unit slot (farmer, then hands), -1 absent. Must
    match the e.pos layout written by hydrate_full."""
    pos = np.full(U, -1, dtype=np.int64)
    pos[0] = _tile_idx(farm["farmer"])
    for u, hxy in enumerate(farm.get("hands", [])[: U - 1]):
        pos[1 + u] = _tile_idx(hxy)
    return pos


def hydrate_full(e, obs0, obs1, step):
    """Both seats' official obs -> complete 1-env torch state, identity
    slots. (Same routine as the deploy agent's _hydrate, kept in sync by
    hand.) Leaves the obs v3 buffers (last_*, opp_est, tracker snapshot)
    untouched: they carry across consecutive hydrations of one episode."""
    e.kind.fill_(K_LOCKED)
    for f in (e.crop, e.animal, e.day0, e.yieldu, e.consec, e.bonus):
        f.zero_()
    e.tended.fill_(False)
    e.cared.fill_(False)
    e.fert_avail.fill_(False)
    e.fert_until.fill_(-1)
    e.lifespan.fill_(-1)
    e.pos.fill_(-1)
    e.shed.zero_()
    e.seeds.zero_()
    e.uinv.zero_()
    e.shops.zero_()

    for s, farm in enumerate(obs0["farms"]):
        e.money[0, s] = float(farm["money"])
        e.quads[0, s] = max(1, len(farm.get("unlocked_quadrants", ["NW"])))
        e.hires_today[0, s] = int(farm.get("hires_today", 0))
        e.n_hands[0, s] = len(farm.get("hands", []))
        e.pos[0, s, 0] = _tile_idx(farm["farmer"])
        for u, hxy in enumerate(farm.get("hands", [])[: U - 1]):
            e.pos[0, s, 1 + u] = _tile_idx(hxy)
        for y, row in enumerate(farm["tiles"]):
            for x, tile in enumerate(row):
                g = y * 10 + x
                if tile is None:
                    e.kind[0, s, g] = K_EMPTY
                    continue
                if tile == "LOCKED":
                    continue
                kind = tile.get("kind")
                if kind == "WEED":
                    e.kind[0, s, g] = K_WEED
                elif kind == "PLANT":
                    e.kind[0, s, g] = K_PLANT
                    e.crop[0, s, g] = spec.CROP_LIST.index(tile["crop"])
                    e.day0[0, s, g] = int(tile.get("planted_day", 0))
                    e.yieldu[0, s, g] = int(tile.get("yield_units", 0))
                    e.tended[0, s, g] = bool(tile.get("watered_today", False))
                    e.consec[0, s, g] = int(
                        tile.get("consecutive_unwatered", 0))
                    fu = tile.get("fertilized_until_day")
                    e.fert_until[0, s, g] = int(fu) if fu is not None else -1
                    ml = tile.get("max_lifespan_step")
                    e.lifespan[0, s, g] = int(ml) if ml is not None else -1
                elif kind in ("COOP", "PASTURE"):
                    e.kind[0, s, g] = K_COOP if kind == "COOP" else K_PASTURE
                    animal = tile.get("animal")
                    if animal:
                        e.animal[0, s, g] = spec.ANIMAL_LIST.index(animal) + 1
                        e.day0[0, s, g] = int(tile.get("placed_day", 0))
                        e.yieldu[0, s, g] = int(tile.get("yield_units", 0))
                        e.tended[0, s, g] = bool(tile.get("fed_today", False))
                        e.cared[0, s, g] = bool(tile.get("cared_today", False))
                        e.consec[0, s, g] = int(
                            tile.get("consecutive_unfed", 0))
                        e.fert_avail[0, s, g] = bool(
                            tile.get("fertilizer_available", False))
                        e.bonus[0, s, g] = int(
                            tile.get("pending_care_bonus", 0))

    for s, obs in ((0, obs0), (1, obs1)):
        private = obs["private"]
        for item, cnt in private.get("shed", {}).items():
            if item in spec.PRODUCT_LIST:
                e.shed[0, s, spec.PRODUCT_LIST.index(item)] = int(cnt)
            elif item in spec.ANIMAL_LIST:
                e.shed[0, s, NP + spec.ANIMAL_LIST.index(item)] = int(cnt)
        for crop, cnt in private.get("seeds", {}).items():
            if crop in spec.CROP_LIST:
                e.seeds[0, s, spec.CROP_LIST.index(crop)] = int(cnt)
        for u, inv in enumerate(private.get("inventories", [])[: U]):
            for item, cnt in (inv or {}).items():
                if item in spec.PRODUCT_LIST:
                    e.uinv[0, s, u, spec.PRODUCT_LIST.index(item)] = int(cnt)
                elif item in spec.ANIMAL_LIST:
                    e.uinv[0, s, u,
                           NP + spec.ANIMAL_LIST.index(item)] = int(cnt)

    for prod, inv in obs0["market"]["inventory"].items():
        if prod in spec.PRODUCT_LIST:
            e.minv[0, spec.PRODUCT_LIST.index(prod)] = int(inv)
    for shop in obs0.get("town", {}).get("unlocked_shops", []):
        if shop in spec.SHOP_LIST:
            e.shops[0, spec.SHOP_LIST.index(shop)] += 1
    e.t = int(step)
    e._sync_clock()


def reset_episode_memory(e):
    """New episode: drop the obs v3 cross-turn state, as the deploy agent
    does on its new-game guard."""
    e._pub_prev = None
    e._track_reset.fill_(True)
    e.opp_est.zero_()
    e.opp_sell.zero_()      # selling-rate EMA (obs v3.1); missed on 09-15, leaked
                            # the previous episode's endgame into ~30 opening steps
    e.last_gate.zero_()
    e.last_verb.zero_()
    e.last_target.zero_()
    e.last_streak.zero_()


def same_turn_deposit(v1, env, s):
    """[NP] bool: product j lands in seat s's shed during THIS turn's unit
    phase (a DROP, or a PLACE of j, by a unit standing on a shed-access
    tile), so a SELL of j executes in the market phase although the pre-turn
    shed shows 0. DROP empties the whole inventory; PLACE deposits one item."""
    dep = np.zeros(NP, dtype=bool)
    for u in range(U):
        pos = int(env.pos[0, s, u])
        if pos < 0 or not bool(env.is_shed_tile[pos]):
            continue
        carried = env.uinv[0, s, u, :NP].numpy() > 0
        op = int(v1["unit_op"][u])
        if op == DROP_OP:
            dep |= carried
        elif spec._PLACE0 <= op < spec._PLACE0 + NP:
            j = op - spec._PLACE0
            dep[j] |= bool(carried[j])
    return dep


def legalize_step(masks, lab, env, v1_by_seat=None):
    """Make every v2 label expressable under this step's masks WITHOUT
    inventing idle labels. lab holds row-shaped [2, ...] torch tensors,
    edited in place. Returns (lab, unit_loss_mask [2,U], sell_loss_mask
    [2,NP]); False = that entry contributes nothing to the BC loss."""
    tv = masks["tile_verb"]                      # [2, 39, 100]
    uv = masks["unit_verb"]                      # [2, U, 39]
    g, v, tg = lab["unit_gate"], lab["unit_verb"], lab["unit_target"]
    ok_v = uv.gather(2, v.unsqueeze(-1)).squeeze(-1)             # [2,U]
    ok_t = tv.gather(1, v.unsqueeze(-1).expand(-1, -1, 100)
                     ).gather(2, tg.unsqueeze(-1)).squeeze(-1)
    # inexpressible intent: keep the expert's gate, drop the unit from the loss
    unit_loss = ~((g > 0) & ~(ok_v & ok_t))
    # amount bounds (PICKUP/PLACE): clamp into the sampled support
    lo, hi = spec.unit_amount_bounds(v, masks)
    lab["unit_amount"] = lab["unit_amount"].clamp(min=1).minimum(hi).maximum(lo)
    fb = spec.farm_amount_bounds(masks)
    for h in ("buy", "seed", "animal"):
        lo, hi = fb[h]
        lab[f"{h}_amount"] = lab[f"{h}_amount"].minimum(hi).maximum(lo)
    # sells against the PRE-TURN shed stock
    stock = masks["sell_upper"]                  # [2, NP] long
    sg, sa = lab["sell_gate"], lab["sell_amount"]
    over = (sg > 0) & (stock > 0) & (sa > stock)
    sa = torch.where(over, stock, sa)            # over-order = sell everything
    lo, hi = fb["sell"]
    sa = sa.minimum(hi).maximum(lo)
    zero = (sg > 0) & (stock == 0)
    sell_loss = torch.ones_like(sg, dtype=torch.bool)
    if v1_by_seat is not None:
        dep = torch.stack([torch.as_tensor(same_turn_deposit(v1_by_seat[s], env, s))
                           for s in (0, 1)])
        sell_loss &= ~(zero & dep)               # drop-then-sell: out of the loss
    lab["sell_gate"] = sg * (~zero).long()       # empty-shed probe orders: gate 0
    lab["sell_amount"] = sa
    hm = masks["hire"]                            # [2, N_HIRE]
    max_h = (hm.long() * torch.arange(hm.shape[1]).view(1, -1)).max(-1).values
    lab["hire"] = lab["hire"].minimum(max_h.unsqueeze(-1))
    lm = masks["land"]
    ok_l = lm.gather(1, lab["land_stage"]).squeeze(-1)
    lab["land_stage"] = lab["land_stage"] * ok_l.long().unsqueeze(-1)
    return lab, unit_loss, sell_loss


def episode_v1_labels(steps, T):
    """Pass 1: stage-1 labels, unit tiles and owned quads for both seats,
    straight from the JSON (all of it is public). Returns
    (v1_by_seat, tiles_by_seat [T,U] each, quads_t [T,2])."""
    v1_by_seat = ([], [])
    tiles_by_seat = (np.full((T, U), -1, np.int64),
                     np.full((T, U), -1, np.int64))
    quads_t = np.ones((T, 2), np.int64)
    for t in range(T):
        farms = steps[t][0]["observation"]["farms"]
        for s in (0, 1):
            v1_by_seat[s].append(invert_action(steps[t + 1][s]["action"]))
            tiles_by_seat[s][t] = _unit_positions(farms[s])
            quads_t[t, s] = max(1, len(farms[s].get("unlocked_quadrants", ["NW"])))
    return v1_by_seat, tiles_by_seat, quads_t


def _store_obs(k, v):
    if k in OBS_INT_KEYS:
        return v.long().clone()
    if k in OBS_BOOL_KEYS:
        return v.bool().clone()
    return v.to(torch.float16).clone()


def build_episode(env, path, out_dir, min_money, max_steps=None):
    d = json.load(open(path, encoding="utf-8"))
    rewards = [float(r) if r is not None else 0.0
               for r in (d.get("rewards") or [0, 0])]
    if max(rewards) < min_money:
        return None
    steps = d["steps"]
    T = len(steps) - 1
    if max_steps:
        T = min(T, int(max_steps))

    # ---- pass 1: labels + intent memory from the JSON ----
    v1_by_seat, tiles_by_seat, quads_t = episode_v1_labels(steps, T)
    unit2 = [lift_episode_units(v1_by_seat[s], tiles_by_seat[s])
             for s in (0, 1)]
    mem = [intent_memory(unit2[s]["unit_gate"], unit2[s]["unit_verb"],
                         unit2[s]["unit_target"]) for s in (0, 1)]
    farm_lab = [[lift_farm(v1_by_seat[s][t], quads_t[t, s]) for s in (0, 1)]
                for t in range(T)]

    # ---- pass 2: hydrate, obs v3, masks, legalise ----
    reset_episode_memory(env)
    obs_acc, mask_acc, ua_acc, lab_acc, ulm_acc, slm_acc = [], [], [], [], [], []
    for t in range(T):
        o0 = steps[t][0]["observation"]
        o1 = steps[t][1]["observation"]
        if "step" in o0 and int(o0["step"]) != t:
            raise AssertionError(f"{path}: obs step {o0.get('step')} != {t}")
        hydrate_full(env, o0, o1, t)
        for s in (0, 1):
            lg, lv, lt, ls = mem[s]
            env.last_gate[0, s] = torch.as_tensor(lg[t])
            env.last_verb[0, s] = torch.as_tensor(lv[t])
            env.last_target[0, s] = torch.as_tensor(lt[t])
            env.last_streak[0, s] = torch.as_tensor(ls[t])
        # _observe = opponent-holdings tracker over consecutive hydrations
        # + encoder + v2 masks, the deploy agent's exact path
        obs, masks = env._observe()
        m2 = {k: v.view(2, *v.shape[1:]).clone() for k, v in masks.items()}
        lab = {}
        for k in UNIT_LABEL_KEYS:
            lab[k] = torch.stack([torch.as_tensor(unit2[s][k][t])
                                  for s in (0, 1)])
        for k in farm_lab[t][0]:
            lab[k] = torch.stack([torch.as_tensor(farm_lab[t][s][k])
                                  for s in (0, 1)])
        lab, ulm, slm = legalize_step(
            m2, lab, env, [v1_by_seat[0][t], v1_by_seat[1][t]])
        # walks with no recoverable intent are not "idle": out of the loss
        ulm &= ~torch.stack([torch.as_tensor(unit2[s]["unit_unresolved"][t])
                             for s in (0, 1)])
        obs_acc.append({k: _store_obs(k, v[0]) for k, v in obs.items()})
        mask_acc.append(m2)
        ua_acc.append((torch.arange(U).unsqueeze(0)
                       < (1 + env.n_hands[0]).long().unsqueeze(-1)).clone())
        lab_acc.append(lab)
        ulm_acc.append(ulm.clone())
        slm_acc.append(slm.clone())

    winner = (0 if rewards[0] > rewards[1] else 1 if rewards[1] > rewards[0]
              else -1)
    shard = {
        "obs": {k: torch.stack([o[k] for o in obs_acc]) for k in obs_acc[0]},
        "masks": {k: torch.stack([m[k] for m in mask_acc])
                  for k in mask_acc[0]},
        "unit_active": torch.stack(ua_acc),
        "unit_loss_mask": torch.stack(ulm_acc),
        "sell_loss_mask": torch.stack(slm_acc),
        "labels": {k: torch.stack([l[k] for l in lab_acc])
                   for k in lab_acc[0]},
        "meta": {"teams": d.get("info", {}).get("TeamNames"),
                 "rewards": rewards, "T": T,
                 "episode_id": d.get("id") or d.get("info", {}).get("EpisodeId"),
                 "obs_version": OBS_VERSION, "winner": winner},
    }
    out = os.path.join(out_dir, os.path.basename(path).replace(".json", ".pt"))
    torch.save(shard, out)
    return T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-money", type=float, default=0.0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=0,
                    help="truncate episodes (smoke builds); 0 = full")
    # parallel workers: worker k of n handles files[k::n]; skip-if-exists
    # makes overlapping worker sets cooperate (rare duplicate builds are
    # benign: same content, last write wins)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--offset", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    env = TorchVecEnv(1, device="cpu", obs_mode="v2", market_mode="fast",
                      compile_unit=False, compile_obs=False,
                      compile_step=False)
    env.reset()
    files = sorted(glob.glob(os.path.join(args.episodes, "**", "*.json"),
                             recursive=True))
    if args.limit:
        files = files[: args.limit]
    files = files[args.offset::max(args.stride, 1)]
    done = skipped = 0
    for f in files:
        out = os.path.join(args.out,
                           os.path.basename(f).replace(".json", ".pt"))
        if os.path.exists(out):
            done += 1
            continue
        t0 = time.time()
        try:
            T = build_episode(env, f, args.out, args.min_money,
                              max_steps=args.max_steps or None)
        except Exception as e:  # noqa: BLE001
            print(f"FAIL {os.path.basename(f)}: {type(e).__name__}: {e}",
                  flush=True)
            continue
        if T is None:
            skipped += 1
            continue
        done += 1
        print(f"[{done}/{len(files)} skip={skipped}] {os.path.basename(f)} "
              f"T={T} {time.time()-t0:.0f}s", flush=True)
    print("BUILD2 DONE", flush=True)


if __name__ == "__main__":
    main()

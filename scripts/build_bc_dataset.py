"""Episodes (official-engine recordings) -> BC training shards.

For every step of every recorded game: hydrate BOTH seats' official
observations into a 1-env TorchVecEnv (full joint state — each seat's obs
carries its own privates), encode the joint observation + action masks,
and label with invert_action(action). One .pt shard per episode:
  {obs: {k: [T,2,...] f16}, masks: {k: [T,2,...] bool},
   labels: {k: [T,2,...] i16/i32}, meta: {...}}

Action-time convention (kaggle-environments): steps[t+1][p]["action"] is
the action produced from steps[t][p]["observation"]. Verified at build
time: step field of obs[t] must equal t.

Usage: python scripts/build_bc_dataset.py --episodes <dir> --out <dir>
"""
import argparse
import glob
import os
import pickle
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch

from kfarm.rl import spec
from kfarm.rl.bc_lift import invert_action
from kfarm.rl.net import encode_joint, compute_masks_t
from kfarm.rl.torch_env import (TorchVecEnv, K_COOP, K_EMPTY, K_LOCKED,
                                K_PASTURE, K_PLANT, K_WEED)


def _to_plain(x):
    """kaggle_environments Struct -> plain python (dict/list) recursively."""
    if hasattr(x, "items"):
        return {k: _to_plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_to_plain(v) for v in x]
    return x


def _tile_idx(xy):
    return int(xy[1]) * 10 + int(xy[0])


def hydrate_full(e, obs0, obs1, step):
    """Both seats' official obs -> complete 1-env torch state, identity slots."""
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

    for s, farm in enumerate(obs0["farms"]):          # public: same in both obs
        e.money[0, s] = float(farm["money"])
        e.quads[0, s] = max(1, len(farm.get("unlocked_quadrants", ["NW"])))
        e.hires_today[0, s] = int(farm.get("hires_today", 0))
        e.n_hands[0, s] = len(farm.get("hands", []))
        e.pos[0, s, 0] = _tile_idx(farm["farmer"])
        for u, hxy in enumerate(farm.get("hands", [])[: spec.MAX_UNITS - 1]):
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
                    e.consec[0, s, g] = int(tile.get("consecutive_unwatered", 0))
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
                        e.consec[0, s, g] = int(tile.get("consecutive_unfed", 0))
                        e.fert_avail[0, s, g] = bool(
                            tile.get("fertilizer_available", False))
                        e.bonus[0, s, g] = int(tile.get("pending_care_bonus", 0))

    for s, obs in ((0, obs0), (1, obs1)):             # privates: own obs only
        private = obs["private"]
        for item, cnt in private.get("shed", {}).items():
            if item in spec.PRODUCT_LIST:
                e.shed[0, s, spec.PRODUCT_LIST.index(item)] = int(cnt)
            elif item in spec.ANIMAL_LIST:
                e.shed[0, s, len(spec.PRODUCT_LIST)
                       + spec.ANIMAL_LIST.index(item)] = int(cnt)
        for crop, cnt in private.get("seeds", {}).items():
            if crop in spec.CROP_LIST:
                e.seeds[0, s, spec.CROP_LIST.index(crop)] = int(cnt)
        for u, inv in enumerate(private.get("inventories", [])[: spec.MAX_UNITS]):
            for item, cnt in (inv or {}).items():
                if item in spec.PRODUCT_LIST:
                    e.uinv[0, s, u, spec.PRODUCT_LIST.index(item)] = int(cnt)

    for prod, inv in obs0["market"]["inventory"].items():
        if prod in spec.PRODUCT_LIST:
            e.minv[0, spec.PRODUCT_LIST.index(prod)] = int(inv)
    for shop in obs0.get("town", {}).get("unlocked_shops", []):
        if shop in spec.SHOP_LIST:
            e.shops[0, spec.SHOP_LIST.index(shop)] += 1
    e.t = int(step)
    e._sync_clock()


def build_episode(env, path, out_dir):
    d = pickle.load(open(path, "rb"))
    steps = d["steps"]
    T = len(steps) - 1                     # label for t comes from steps[t+1]
    obs_acc, mask_acc, lab_acc = [], [], []
    for t in range(T):
        o0 = _to_plain(steps[t][0]["obs"])
        o1 = _to_plain(steps[t][1]["obs"])
        if o0 is None or o1 is None:
            break
        if "step" in o0 and int(o0["step"]) != t:
            raise AssertionError(f"{path}: obs step {o0.get('step')} != {t}")
        o1.setdefault("step", t)
        hydrate_full(env, o0, o1, t)
        obs = encode_joint(env)
        masks = compute_masks_t(env)
        a0 = invert_action(_to_plain(steps[t + 1][0]["action"]))
        a1 = invert_action(_to_plain(steps[t + 1][1]["action"]))
        # legalize vs masks: clone what EXECUTED, not what was submitted —
        # sells clamp to stock (engine rule), masked-illegal ops become PASS
        # (engine rejects them), hire/land clamp to the legal grid.
        for s, a in ((0, a0), (1, a1)):
            su = masks["sell_upper"].view(2, -1)[s].cpu().numpy()
            a["sell"] = np.minimum(a["sell"], su.astype(np.int64))
            om = masks["unit_op"].view(2, spec.MAX_UNITS, -1)[s].cpu().numpy()
            for u in range(spec.MAX_UNITS):
                if not om[u, a["unit_op"][u]]:
                    a["unit_op"][u] = spec.OP_PASS
                    a["unit_qty"][u] = 0
            hm = masks["hire"].view(2, -1)[s].cpu().numpy()
            max_h = int(np.max(np.nonzero(hm)[0])) if hm.any() else 0
            a["hire"][0] = min(a["hire"][0], max_h)
            lm = masks["land"].view(2, -1)[s].cpu().numpy()
            max_l = int(np.max(np.nonzero(lm)[0])) if lm.any() else 0
            a["land"][0] = min(a["land"][0], max_l)
        obs_acc.append({k: v[0].to(torch.float16).clone() for k, v in obs.items()})
        m = {k: v.view(2, *v.shape[1:]).clone() if v.shape[0] == 2
             else v[0].clone() for k, v in masks.items()}
        m["unit_active"] = (torch.arange(spec.MAX_UNITS).unsqueeze(0)
                            < (1 + env.n_hands[0]).long().unsqueeze(-1))
        mask_acc.append(m)
        lab_acc.append({k: torch.stack([torch.as_tensor(a0[k]),
                                        torch.as_tensor(a1[k])]) for k in a0})
    shard = {
        "obs": {k: torch.stack([o[k] for o in obs_acc]) for k in obs_acc[0]},
        "masks": {k: torch.stack([m[k] for m in mask_acc]) for k in mask_acc[0]},
        "labels": {k: torch.stack([l[k] for l in lab_acc]) for k in lab_acc[0]},
        "meta": {"a": d["a"], "b": d["b"], "seed": d["seed"],
                 "final": d["final"], "T": T},
    }
    out = os.path.join(out_dir, os.path.basename(path).replace(".pkl", ".pt"))
    torch.save(shard, out)
    return T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    env = TorchVecEnv(1, device="cpu", obs_mode="joint", reward_mode="margin_econ",
                      margin_econ_symlog=True, stagger=False)
    env.reset()
    files = sorted(glob.glob(os.path.join(args.episodes, "*.pkl")))
    if args.limit:
        files = files[: args.limit]
    done = 0
    for f in files:
        out = os.path.join(args.out,
                           os.path.basename(f).replace(".pkl", ".pt"))
        if os.path.exists(out):
            done += 1
            continue
        t0 = time.time()
        try:
            T = build_episode(env, f, args.out)
        except Exception as e:  # noqa: BLE001
            print(f"FAIL {os.path.basename(f)}: {e}", flush=True)
            continue
        done += 1
        print(f"[{done}/{len(files)}] {os.path.basename(f)} T={T} "
              f"{time.time()-t0:.0f}s", flush=True)
    print("BUILD DONE", flush=True)


if __name__ == "__main__":
    main()

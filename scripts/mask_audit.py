"""Mask audit: which unit verbs does our mask FORBID that the engine would APPLY?

The full-shed DROP was one such prune, and restoring it was worth 78/94
points against the forbidding mask at u500/u1000. This finds any others.

Method: play real games in the reference engine (kfarm.engine.Engine is the
parity-checked copy of it) with a real policy on both seats, so the states
are the ones training sees. At every step, for every unit and every unit
verb the TRAINING mask (spec.compute_masks2_t, the v2 builder every run uses,
on a hydrated torch env)
marks illegal, apply that verb to a deep copy of the engine state through
the engine's own _apply_unit_action and see whether anything changed.

  masked & engine applies  -> a LOST OPTION (the bug class we are after)
  masked & engine no-ops   -> the mask is right
  legal  & engine no-ops   -> a wasted-turn option the mask could prune
                              (reported as a count only; not the question)

Also compares the deploy-side mask (spec._unit_op_mask) to the training
mask on the same states: any disagreement means the deployed agent and the
trained policy see different legality.

Usage: mask_audit.py --weights runs/x.pt [--games 4] [--steps 720]
"""
import argparse
import copy
import importlib.util
import os
import sys
from collections import Counter
from pathlib import Path

ROOT = str(Path(__file__).resolve().parents[1])
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
os.environ.setdefault("KFARM_DETERMINISTIC", "1")


from kfarm import engine as ENG  # noqa: E402
from kfarm.rl import spec  # noqa: E402
from kfarm.rl.torch_env import TorchVecEnv  # noqa: E402
from build_bc_dataset2 import hydrate_full, reset_episode_memory  # noqa: E402

U = spec.MAX_UNITS
OP_NAME = (spec.OP_MOVES + spec.OP_SIMPLE
           + ["PLANT_" + c for c in spec.CROP_LIST]
           + ["PICKUP_" + c for c in spec.CARRYABLE]
           + ["PLACE_" + c for c in spec.CARRYABLE] + ["GOTO"])
assert len(OP_NAME) == spec.N_OPS


def load_side(weights, name):
    path = os.path.join(ROOT, "kfarm", "deploy", "kaggle_agent.py")
    sp = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(sp)
    sys.modules[name] = mod
    sp.loader.exec_module(mod)
    mod._init(weights)
    return mod


def tile_kind(farm, pos):
    x, y = pos
    t = farm["tiles"][y][x]
    if t == "LOCKED":
        return "locked"
    if t is None:
        return "empty"
    if not isinstance(t, dict):
        return str(t)
    if "animal" in t:
        return "animal"
    k = t.get("kind", "?")
    return k.lower()


def unit_op_from_v2(m2, env):
    """The v2 masks (tile_verb [rows,V,G], unit_verb [rows,U,V]) folded into
    the flat per-unit op mask [2,U,N_OPS] this audit walks: op legal iff the
    verb is legal for the unit AND legal on the tile it stands on. Moves and
    PASS have no verb; moves follow the board edge as the engine does."""
    import torch
    tv = m2["tile_verb"].view(2, spec.N_VERBS, 100)
    uv = m2["unit_verb"].view(2, U, spec.N_VERBS)
    pos = env.pos[0]                                             # [2,U]
    out = torch.zeros(2, U, spec.N_OPS, dtype=torch.bool)
    for p in (0, 1):
        for u in range(U):
            t = int(pos[p, u])
            if t < 0:
                out[p, u, spec.OP_PASS] = True
                continue
            x, y = t % 10, t // 10
            out[p, u, 0] = y > 0; out[p, u, 1] = y < 9; out[p, u, 2] = x < 9; out[p, u, 3] = x > 0
            out[p, u, spec.OP_PASS] = True
            for v in range(spec.N_VERBS):
                out[p, u, spec.VERB0 + v] = bool(uv[p, u, v] and tv[p, v, t])
    return out


def applies(eng, p, u, action):
    """True if the engine changes the farm or private state for this action."""
    farm = copy.deepcopy(eng.farms[p])
    priv = copy.deepcopy(eng.privates[p])
    day = eng.t // eng.turns_per_day
    ENG._apply_unit_action(farm, priv, u, action, eng.board_size, day,
                           eng.turns_per_day, eng.shed_capacity)
    return farm != eng.farms[p] or priv != eng.privates[p]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--games", type=int, default=4)
    ap.add_argument("--steps", type=int, default=720)
    ap.add_argument("--seed0", type=int, default=9000)
    a = ap.parse_args()

    sides = [load_side(a.weights, "kfarm_audit_a"), load_side(a.weights, "kfarm_audit_b")]
    tenv = TorchVecEnv(1, device="cpu", obs_mode="v2", market_mode="fast",
                       compile_unit=False, compile_obs=False, compile_step=False)
    tenv.reset()

    lost = Counter()          # (op, tile kind) masked by training mask, engine applies
    lost_ex = {}
    right = Counter()         # masked, engine no-ops
    waste = Counter()         # legal, engine no-ops
    disagree = Counter()      # (op, which side allows) training vs deploy mask
    n_unit_steps = 0

    for g in range(a.games):
        eng = ENG.Engine(seed=a.seed0 + g)
        for m in sides:
            m._last_step = -1
        reset_episode_memory(tenv)
        for t in range(min(a.steps, eng.episode_steps - 1)):
            obs = [eng.observe(0), eng.observe(1)]
            # ---- the masks on this state ----
            hydrate_full(tenv, obs[0], obs[1], t)
            tenv._observe()
            m2 = spec.compute_masks2_t(tenv)
            tm = unit_op_from_v2(m2, tenv)
            for p in (0, 1):
                farm, priv = eng.farms[p], eng.privates[p]
                n_units = 1 + len(farm.get("hands", []))
                for u in range(min(n_units, U)):
                    pos = ENG._farmer_position(farm, u)
                    if pos is None:
                        continue
                    n_unit_steps += 1
                    dm = spec._unit_op_mask(eng, farm, priv, u, pos)
                    kind = tile_kind(farm, pos)
                    for op in range(spec.N_OPS):
                        if op == spec._GOTO or op == spec.OP_PASS:
                            continue
                        train_ok = bool(tm[p, u, op])
                        dep_ok = bool(dm[op])
                        if train_ok != dep_ok:
                            disagree[(OP_NAME[op], "train" if train_ok else "deploy")] += 1
                        action = spec._op_to_engine(op, 1, pos=None, target=None)
                        if train_ok:
                            if not applies(eng, p, u, action):
                                waste[OP_NAME[op]] += 1
                        else:
                            if applies(eng, p, u, action):
                                lost[(OP_NAME[op], kind)] += 1
                                lost_ex.setdefault((OP_NAME[op], kind), (g, t, p, u, pos))
                            else:
                                right[OP_NAME[op]] += 1
            # ---- advance with the real policy ----
            acts = [sides[p].agent(obs[p], None) for p in (0, 1)]
            eng.step(acts)
            if eng.done:
                break
        print("game %d done, t=%d" % (g, eng.t), flush=True)

    print("\nunit-steps audited:", n_unit_steps)
    print("\n=== MASKED BY THE TRAINING MASK, BUT THE ENGINE APPLIES IT (lost options) ===")
    if not lost:
        print("  none")
    for (op, kind), n in sorted(lost.items(), key=lambda kv: -kv[1]):
        g, t, p, u, pos = lost_ex[(op, kind)]
        print("  %-22s on %-8s tile: %6d times   e.g. game %d step %d seat %d unit %d at %s"
              % (op, kind, n, g, t, p, u, pos))
    print("\n=== training mask vs deploy mask disagreements ===")
    if not disagree:
        print("  none")
    for (op, side), n in sorted(disagree.items(), key=lambda kv: -kv[1]):
        print("  %-22s allowed only by the %s mask: %d" % (op, side, n))
    print("\n=== legal but the engine no-ops it (wasted-turn options, count only) ===")
    for op, n in sorted(waste.items(), key=lambda kv: -kv[1])[:12]:
        print("  %-22s %d" % (op, n))
    print("\n=== masked and correctly so (engine no-ops), by verb ===")
    print("  " + ", ".join("%s:%d" % (op, n) for op, n in sorted(right.items(), key=lambda kv: -kv[1])[:14]))


if __name__ == "__main__":
    main()

"""Replay engine orders -> v2 OWL-ladder BC labels, in one pass.

Was bc_invert.py + bc_lift2.py. They were never alternatives: inversion
produces v1 head labels and the lift turns those into the v2 labels we
actually train on, so every caller ran them back to back. The v1 labels are
an intermediate of this module now, not a public format.

Stage 1 (was bc_invert): the inverse of spec.ground_actions -- an engine
action dict from a replay back into head-native labels.

Stage 2 (was bc_lift2): lift to the v2 action space, including the lookahead
intention recovery -- a MOVE frame is labelled with the verb and tile of the
next real act within LOOKAHEAD steps, which is what makes a walk supervise the
intention that caused it rather than the step itself. A recovered intent never
crosses midnight: the engine fires every hand and teleports the farmer to
spawn at end of day, so the next act in the same unit slot on the next day
belongs to a different unit (measured 10.7% of synthetic labels before the
reset).
"""

import numpy as np

from . import spec
from .spec import (ANIMAL_LIST, BUYABLE, CARRYABLE, CROP_LIST, MAX_UNITS,
                   OP_MOVES, OP_PASS, OP_SIMPLE, PRODUCT_LIST,
                   _PICKUP0, _PLACE0, _PLANT0)


# ------------------------------------------------------------------------
# stage 1: engine orders -> v1 head labels (was bc_invert.py)
# ------------------------------------------------------------------------

_SIMPLE_IDX = {name: 4 + i for i, name in enumerate(OP_SIMPLE)}
_MOVE_IDX = {name: i for i, name in enumerate(OP_MOVES)}
_CROP_IDX = {c: i for i, c in enumerate(CROP_LIST)}
_CARRY_IDX = {c: i for i, c in enumerate(CARRYABLE)}
_PROD_IDX = {p: i for i, p in enumerate(PRODUCT_LIST)}
_ANIMAL_IDX = {a: i for i, a in enumerate(ANIMAL_LIST)}
_BUY_IDX = {b: i for i, b in enumerate(BUYABLE)}


def _qty(op, default=1):
    """Quantity arg: may be int, numeric string, or absent (engine default 1)."""
    if len(op) < 3:
        return default
    try:
        return int(np.clip(int(float(op[2])), 0, spec.QTY_MAX))
    except (TypeError, ValueError):
        return default


def invert_unit_op(op):
    """Engine unit op (list) -> (op_idx, qty). Malformed -> (PASS, 0)."""
    if not op or not isinstance(op, (list, tuple)):
        return OP_PASS, 0
    head = op[0]
    if head in _MOVE_IDX:
        return _MOVE_IDX[head], 0
    if head in _SIMPLE_IDX:
        return _SIMPLE_IDX[head], 0
    if head == "PLANT" and len(op) >= 2 and op[1] in _CROP_IDX:
        return _PLANT0 + _CROP_IDX[op[1]], 0
    if head == "PICKUP" and len(op) >= 2 and op[1] in _CARRY_IDX:
        return _PICKUP0 + _CARRY_IDX[op[1]], _qty(op)
    if head == "PLACE" and len(op) >= 2 and op[1] in _CARRY_IDX:
        return _PLACE0 + _CARRY_IDX[op[1]], _qty(op)
    return OP_PASS, 0


def invert_action(action):
    """Engine action dict -> head label dict (numpy int arrays per head)."""
    labels = {
        "unit_op": np.full(MAX_UNITS, OP_PASS, dtype=np.int64),
        # recorded games contain raw directional moves, never GOTO, so the
        # target label is unused -- but the key must exist to be spec-complete
        "unit_target": np.zeros(MAX_UNITS, dtype=np.int64),
        "unit_qty": np.zeros(MAX_UNITS, dtype=np.int64),
        "sell": np.zeros(len(PRODUCT_LIST), dtype=np.int64),
        "buy": np.zeros(len(BUYABLE), dtype=np.int64),
        "buy_seed": np.zeros(len(CROP_LIST), dtype=np.int64),
        "buy_animal": np.zeros(len(ANIMAL_LIST), dtype=np.int64),
        "hire": np.zeros(1, dtype=np.int64),
        "land": np.zeros(1, dtype=np.int64),
    }
    if not isinstance(action, dict):
        return labels
    units = [action.get("farmer")] + list(action.get("hands") or [])
    for u, op in enumerate(units[:MAX_UNITS]):
        oi, q = invert_unit_op(op)
        labels["unit_op"][u] = oi
        labels["unit_qty"][u] = q
    for order in (action.get("market") or []):
        if not order or not isinstance(order, (list, tuple)):
            continue
        kind = order[0]
        if kind == "SELL" and len(order) >= 2 and order[1] in _PROD_IDX:
            labels["sell"][_PROD_IDX[order[1]]] += _qty(order)
        elif kind == "BUY_PRODUCT" and len(order) >= 2 and order[1] in _BUY_IDX:
            labels["buy"][_BUY_IDX[order[1]]] += _qty(order)
        elif kind == "BUY_SEED" and len(order) >= 2 and order[1] in _CROP_IDX:
            labels["buy_seed"][_CROP_IDX[order[1]]] += _qty(order)
        elif kind == "BUY_ANIMAL" and len(order) >= 2 and order[1] in _ANIMAL_IDX:
            labels["buy_animal"][_ANIMAL_IDX[order[1]]] += _qty(order)
        elif kind == "HIRE":
            labels["hire"][0] += 1
        elif kind == "BUY_LAND":
            labels["land"][0] += 1
    labels["sell"] = np.clip(labels["sell"], 0, spec.SELL_MAX)
    labels["buy"] = np.clip(labels["buy"], 0, spec.SELL_MAX)
    labels["buy_seed"] = np.clip(labels["buy_seed"], 0, spec.SEED_MAX)
    labels["buy_animal"] = np.clip(labels["buy_animal"], 0, spec.SELL_MAX)
    labels["hire"] = np.clip(labels["hire"], 0, spec.N_HIRE - 1)
    labels["land"] = np.clip(labels["land"], 0, spec.N_LAND - 1)
    return labels

# ------------------------------------------------------------------------
# stage 2: v1 labels -> v2 OWL-ladder labels (was bc_lift2.py)
# ------------------------------------------------------------------------

LOOKAHEAD = 24          # steps: one day; board walks are <= 18 Manhattan
TURNS_PER_DAY = 24      # engine turnsPerDay: units are fired/teleported here
U = spec.MAX_UNITS


def lift_episode_units(v1_labels, unit_tiles, turns_per_day=TURNS_PER_DAY):
    """Per-seat unit lift. v1_labels: list of T dicts (stage-1 output for ONE
    seat); unit_tiles: [T, U] int array of unit positions (-1 absent).

    Returns dict of [T, U] arrays:
      unit_gate, unit_verb, unit_target, unit_amount  -- the labels
      unit_intent_src  -- for a synthetic (MOVE) label, the step of the act
                          the intent was recovered from; -1 otherwise
      unit_unresolved  -- True where the unit MOVEd but no intent could be
                          recovered inside the day (gate label 0; a caller
                          that wants to keep "idle" out of the loss for these
                          frames masks them)
    The carried-back intent is dropped at every midnight for hands AND the
    farmer, so no synthetic label supervises the next day's unit.
    """
    T = len(v1_labels)
    gate = np.zeros((T, U), dtype=np.int64)
    verb = np.zeros((T, U), dtype=np.int64)
    tgt = np.zeros((T, U), dtype=np.int64)
    amt = np.ones((T, U), dtype=np.int64)
    src = np.full((T, U), -1, dtype=np.int64)
    unresolved = np.zeros((T, U), dtype=bool)
    for u in range(U):
        nxt = None                       # (step, verb, target, qty)
        for t in range(T - 1, -1, -1):
            if nxt is not None and nxt[0] // turns_per_day != t // turns_per_day:
                nxt = None               # midnight: a different unit tomorrow
            op = int(v1_labels[t]["unit_op"][u])
            here = int(unit_tiles[t, u])
            if op >= spec.VERB0:                       # real act, in place
                v = op - spec.VERB0
                q = max(int(v1_labels[t]["unit_qty"][u]), 1)
                if here >= 0:
                    gate[t, u], verb[t, u] = 1, v
                    tgt[t, u], amt[t, u] = here, q
                    nxt = (t, v, here, q)
            elif op < OP_PASS:                          # directional MOVE
                if nxt is not None and nxt[0] - t <= LOOKAHEAD and here >= 0:
                    gate[t, u], verb[t, u] = 1, nxt[1]
                    tgt[t, u], amt[t, u] = nxt[2], nxt[3]
                    src[t, u] = nxt[0]
                elif here >= 0:
                    unresolved[t, u] = True    # walking, intent unrecoverable
            # PASS: gate 0; intent survives a pause (nxt kept)
    return {"unit_gate": gate, "unit_verb": verb,
            "unit_target": tgt, "unit_amount": amt,
            "unit_intent_src": src, "unit_unresolved": unresolved}


def intent_memory(gate, verb, tgt):
    """obs v3 last-intent memory from the lifted labels of ONE seat.

    Row t is what the policy sees at obs t: the intent it committed to at
    t-1, with the streak counting consecutive repeats -- the exact update
    TorchVecEnv.step applies to its last_gate/last_verb/last_target/
    last_streak buffers (same = gate, verb and target all repeat; streak =
    streak + 1 if same else gate). Memory at t=0 is empty.
    Returns (last_gate, last_verb, last_target, last_streak), each [T, U].
    """
    T, n = gate.shape
    lg = np.zeros((T, n), dtype=np.int64)
    lv = np.zeros((T, n), dtype=np.int64)
    lt = np.zeros((T, n), dtype=np.int64)
    ls = np.zeros((T, n), dtype=np.int64)
    for t in range(1, T):
        g, v, tg = gate[t - 1], verb[t - 1], tgt[t - 1]
        same = (g > 0) & (lg[t - 1] > 0) & (v == lv[t - 1]) & (tg == lt[t - 1])
        ls[t] = np.where(same, ls[t - 1] + 1, (g > 0).astype(np.int64))
        lg[t], lv[t], lt[t] = g, v, tg
    return lg, lv, lt, ls


def lift_farm(v1, quads):
    """One step's farm labels for one seat. v1: stage-1 dict; quads: int
    owned quadrants at this step. Amounts are >=1 (gate owns the zero)."""
    def split(counts, cap):
        c = np.clip(counts, 0, cap)
        g = (c > 0).astype(np.int64)
        a = np.maximum(c, 1)
        return g, a

    sell_g, sell_a = split(v1["sell"], spec.SELL_MAX)
    buy_g, buy_a = split(v1["buy"], spec.SELL_MAX)
    seed_g, seed_a = split(v1["buy_seed"], spec.SEED_AMT_MAX)
    anim_g, anim_a = split(v1["buy_animal"], spec.SELL_MAX)
    stage = int(quads) if (int(v1["land"][0]) > 0 and int(quads) < 4) else 0
    return {
        "sell_gate": sell_g, "sell_amount": sell_a,
        "buy_gate": buy_g, "buy_amount": buy_a,
        "seed_gate": seed_g, "seed_amount": seed_a,
        "animal_gate": anim_g, "animal_amount": anim_a,
        "hire": np.clip(v1["hire"], 0, spec.N_HIRE - 1),
        "land_stage": np.array([stage], dtype=np.int64),
    }

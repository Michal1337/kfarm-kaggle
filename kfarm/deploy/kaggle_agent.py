"""Kaggle submission agent: a trained checkpoint driving the official env.

Per turn: hydrate a 1-env TorchVecEnv from the official observation (all
public state + own privates), run the exact training encoder + policy on
CPU, then ground the sampled heads through spec.ground_actions into the
official action dict.

Deploy gaps (accepted): the opponent's shed/seeds/inventories are hidden in
the real game -> zeros, plus the obs v3 public-info tracker estimate; the
opponent's private tokens are masked from my actor anyway. Every public
field of the official observation is hydrated (audited 2026-09-05: 1440
hydrations, 0 differences); plants have no hidden accrual -- yield_units IS
the watering bonus, and animals' pending_care_bonus is exposed and mapped.

Robustness: torch threads are capped (the host core count oversubscribes a
CPU-limited container; measured 168 ms mean / 7 s max per act at 16 threads
under contention vs 39 / 61 ms at 1-2 threads, against actTimeout 1 s), and
any exception inside a turn returns PASS (one lost turn) instead of
propagating (status ERROR = a lost game).
"""

import os

import numpy as np
import torch

from kfarm.rl import spec
from kfarm.rl.config import TrainConfig, EnvConfig, PPOTrainConfig  # noqa: F401
from kfarm.rl.net import ModelConfig
from kfarm.rl.torch_env import (TorchVecEnv, K_LOCKED, K_EMPTY, K_WEED,
                                K_COOP, K_PASTURE, K_PLANT)

_QUAD_OF_NAME = {"NW": 0, "NE": 1, "SW": 2, "SE": 3}
_DET = os.environ.get("KFARM_DETERMINISTIC", "") not in ("", "0", "false")
_env = None
_model = None


def _init(ckpt_path):
    global _env, _model
    # 2 threads: the batch-2 forward is launch-bound, more threads only add
    # contention with the opponent's process and the framework (see header)
    torch.set_num_threads(max(1, min(2, os.cpu_count() or 1)))
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    state = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    state = { (k[len("_orig_mod."):] if k.startswith("_orig_mod.") else k): v
              for k, v in state.items() }
    # obs v3 auto-migration: pre-v3 checkpoints get zero columns for the new
    # input channels and a zero last-verb embedding -- provably behaviour-
    # preserving (a zero column ignores its channel, a zero row adds
    # nothing), same transform as scripts/migrate_obs_v3.py. Real shape
    # mismatches on other keys still fail loudly below.
    from kfarm.rl.net import C_READER, C_UNIT2
    for key, want in (("stem_unit.net.0.weight", C_UNIT2),
                      ("stem_reader.net.0.weight", C_READER)):
        w = state.get(key)
        if w is not None and w.shape[1] < want:
            state[key] = torch.cat(
                [w, torch.zeros(w.shape[0], want - w.shape[1], dtype=w.dtype)],
                dim=1)
    if "lastverb_emb.weight" not in state:
        d_emb = state["stem_unit.net.0.weight"].shape[0]
        from kfarm.rl import spec as _spec
        state["lastverb_emb.weight"] = torch.zeros(_spec.N_VERBS + 1, d_emb)
    if not any(k.startswith("ptr_q.") for k in state):
        raise RuntimeError(
            f"{ckpt_path} is not a v2 (KfarmNet2) checkpoint. The v1 and joint "
            "networks were removed -- every checkpoint we ship is v2.")
    # The checkpoint's own env switches: a net trained before a switch existed
    # (the capped tracker 09-13, the full-shed DROP mask 09-16) carries the
    # values it trained with in "deploy_env", so it sees the observations and
    # legal actions it learned on. No entry = today's defaults, unchanged.
    env_kw = {}
    if isinstance(ck, dict):
        env_kw = {k: bool(v) for k, v in (ck.get("deploy_env") or {}).items()
                  if k in ("opp_sell_feat", "track_visible_cap",
                           "mask_shed_room", "legality_masks")}
    # channel 8 neutralised for a net that never trained with it fed (no
    # marker = no channel): the rule the trainer and roundrobin already apply
    from kfarm.rl.net import align_opp_sell
    state = align_opp_sell(ck, state, env_kw.get("opp_sell_feat", True),
                           tag="weights")
    _env = TorchVecEnv(1, device="cpu", obs_mode="v2", market_mode="fast",
                       compile_unit=False, compile_obs=False, compile_step=False,
                       **env_kw)
    _env.reset()
    # gen2 production shape: grid-5 stem-key pointer, mixture_k 4. act() merges
    # the translated primitive keys into its action dict, so spec.ground_actions
    # consumes it as-is. aux_margin is off: those params are absent from every
    # checkpoint we train, and a strict load must fail loudly on real mismatches.
    from kfarm.rl.net import KfarmNet2, model_cfg_of
    # the checkpoint's OWN architecture (trainer-stamped model_cfg, else the
    # shapes with n_heads assumed); the historical 128/4/8 net is only the
    # fallback for checkpoints that predate the stamp
    legacy = ModelConfig(arch="v2", board_grid=5, embed_dim=128,
                         depth=4, n_heads=8, mixture_k=4,
                         amount_stats="sampled", aux_margin=False)
    _model = KfarmNet2(model_cfg_of(ck, state, legacy, path=ckpt_path,
                                    tag="weights"))
    _model.load_state_dict(state)
    _model.eval()


def _tile_idx(xy):
    return int(xy[1]) * 10 + int(xy[0])


def _hydrate(obs):
    """Write official observation into the 1-env torch state (both seats).

    SLOT MAPPING (deliberate, 2026-08-17): self-play converged to a stable
    role equilibrium attached to ENCODING slots — slot 1 learned the
    dominant "presser" role (wins ~70-80% of mirror games in every arena
    tested). Physical seats are labels we control at hydration, so WE ALWAYS
    OCCUPY SLOT 1 and put the opponent in slot 0, whichever chair Kaggle
    assigns. The accidental asymmetry becomes an asset.
    """
    e = _env
    me = int(obs["player"])
    slot_of = lambda p: 1 if p == me else 0
    # zero per-seat state we rebuild every turn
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

    for p, farm in enumerate(obs["farms"]):
        s = slot_of(p)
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

    private = obs["private"]
    for item, cnt in private.get("shed", {}).items():
        if item in spec.PRODUCT_LIST:
            _env.shed[0, 1, spec.PRODUCT_LIST.index(item)] = int(cnt)
        elif item in spec.ANIMAL_LIST:
            _env.shed[0, 1, len(spec.PRODUCT_LIST)
                      + spec.ANIMAL_LIST.index(item)] = int(cnt)
    for crop, cnt in private.get("seeds", {}).items():
        if crop in spec.CROP_LIST:
            e.seeds[0, 1, spec.CROP_LIST.index(crop)] = int(cnt)
    for u, inv in enumerate(private.get("inventories", [])[: spec.MAX_UNITS]):
        for item, cnt in (inv or {}).items():
            if item in spec.PRODUCT_LIST:
                e.uinv[0, 1, u, spec.PRODUCT_LIST.index(item)] = int(cnt)
            elif item in spec.ANIMAL_LIST:
                # CARRIED ANIMALS. Products-only here silently deleted any
                # carried animal from the rebuilt state each turn, so the
                # PLACE mask (which requires the item in hand) made placing
                # an animal permanently illegal on the official engine --
                # measured: 0 animals in 30 days deployed vs a herd of 7 by
                # day 10 for the same weights in the torch env.
                e.uinv[0, 1, u, len(spec.PRODUCT_LIST)
                       + spec.ANIMAL_LIST.index(item)] = int(cnt)

    for prod, inv in obs["market"]["inventory"].items():
        if prod in spec.PRODUCT_LIST:
            e.minv[0, spec.PRODUCT_LIST.index(prod)] = int(inv)
    for shop in obs.get("town", {}).get("unlocked_shops", []):
        if shop in spec.SHOP_LIST:
            e.shops[0, spec.SHOP_LIST.index(shop)] += 1

    e.t = int(obs["step"])
    e._sync_clock()


class _Shim:
    """Just enough engine-face for spec.ground_actions."""
    def __init__(self, obs):
        me = int(obs["player"])
        self.farms = list(obs["farms"])
        self.privates = {me: obs["private"]}
        self.market = {"prices": dict(obs["market"]["prices"])}


_last_step = -1
_my_intent = None      # (gate, verb, target, streak) tensors [U] for MY seat
_PASS = {"farmer": ["PASS"], "hands": [], "market": []}


def agent(obs, config=None):
    """Official entry point. Any failure inside a turn costs that turn, not
    the game: the framework scores an exception as ERROR (a loss) while a
    PASS is a no-op turn. The traceback goes to stderr for the episode log."""
    try:
        return _agent_turn(obs, config)
    except Exception:              # noqa: BLE001 -- deliberate catch-all
        import sys
        import traceback
        traceback.print_exc(file=sys.stderr)
        try:
            n_hands = len(obs["farms"][int(obs["player"])].get("hands", []))
        except Exception:          # noqa: BLE001
            n_hands = 0
        return {"farmer": ["PASS"], "hands": [["PASS"]] * n_hands, "market": []}


def _agent_turn(obs, config=None):
    global _last_step, _my_intent
    if _model is None:
        _init(os.environ.get("KFARM_WEIGHTS") or os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(
                os.path.abspath(__file__)))), "weights.pt"))
    me = int(obs["player"])
    step_now = int(obs.get("step", 0))
    if step_now <= _last_step:
        # new game in a reused process: drop all cross-turn tracker state
        _env._pub_prev = None
        _env._track_reset[:] = True
        _env.opp_est.zero_()
        _env.opp_sell.zero_()
        _my_intent = None
    _last_step = step_now
    _hydrate(obs)
    # obs v3 last-intent memory for MY units (always hydrated into slot 1).
    # The opponent's intents are hidden and stay zero -- harmless, since
    # their unit tokens sit in their attention block, masked from my actor.
    _env.last_gate.zero_()
    _env.last_verb.zero_()
    _env.last_target.zero_()
    _env.last_streak.zero_()
    if _my_intent is not None:
        g, v, t, k = _my_intent
        _env.last_gate[0, 1] = g
        _env.last_verb[0, 1] = v
        _env.last_target[0, 1] = t
        _env.last_streak[0, 1] = k
    # _observe runs the opponent-holdings tracker (_track_public) off the
    # persistent env: hydration rewrites state in place each turn, so
    # consecutive hydrations ARE the public history the tracker needs.
    o, m = _env._observe()
    # KFARM_DETERMINISTIC=1 -> argmax/median action selection instead of
    # sampling. Measured motive (2026-08-27): a diffuse policy (entropy
    # ~5) sampled its way into losses against the STARTER bot on the
    # official engine while scoring 132k in training eval; sharp policies
    # (entropy ~1) swept the same gauntlet. Sampling costs nothing when
    # the policy is peaked and everything when it is not.
    with torch.no_grad():
        out = _model.act(o, m, deterministic=_DET)
    act = {k: np.asarray(v[1].cpu()) for k, v in out.actions.items()}
    if "unit_gate" in out.actions:
        g = out.actions["unit_gate"][1].long().cpu()
        v = out.actions["unit_verb"][1].long().cpu()
        t = out.actions["unit_target"][1].long().cpu()
        if _my_intent is not None:
            pg, pv, pt, pk = _my_intent
            same = (g > 0) & (pg > 0) & (v == pv) & (t == pt)
            k = torch.where(same, pk + 1, (g > 0).long())
        else:
            k = (g > 0).long()
        _my_intent = (g, v, t, k)
    return spec.ground_actions(_Shim(obs), me, act)

"""Per-action audit of the animal chain: what does a policy actually DO?

Rolls a checkpoint (v1 or v2, auto-detected) through aligned 720-step
episodes in TorchVecEnv and counts, from raw state diffs (not proposed
actions), every link of the funnel:

    buy (market -> shed) -> pickup (shed -> hands) -> place (hands -> tile)
    -> feed / care (day-end flags) -> delivery -> collect (tile -> hands)

plus the loss channels: deaths (2 unfed days), cap-overflow at delivery,
banked-bonus wipes (unfed on delivery day), and yield destroyed by death.

Usage:
  python scripts/husbandry_probe.py --ckpt runs/v2_champ_frozen.pt \
      --envs 8 --frac 1.0 --animals 10 --quads 3 --wheat 100 --money 0
"""

import argparse
import sys

import torch

sys.path.insert(0, ".")

from kfarm.rl import spec
from kfarm.rl.net import ModelConfig
from kfarm.rl.torch_env import TorchVecEnv

NP = len(spec.PRODUCT_LIST)
NA = len(spec.ANIMAL_LIST)


def load_model(path):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    state = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    state = {(k[len("_orig_mod."):] if k.startswith("_orig_mod.") else k): v
             for k, v in state.items()}
    is_v2 = any(k.startswith("ptr_q.") for k in state)
    if is_v2:
        from kfarm.rl.net import KfarmNet2
        model = KfarmNet2(ModelConfig(arch="v2", board_grid=5, embed_dim=128,
                                      depth=4, n_heads=8, mixture_k=4,
                                      amount_stats="sampled", aux_margin=False))
        model.load_state_dict(state)
    else:
        from kfarm.rl.net import KfarmJointNet
        # pre-GOTO export shim: op head grew 44 -> 45 when GOTO was added
        # for v2 intention grounding. Pad a never-sampled GOTO row (bias
        # -20) and let the (unused-for-v1) target head keep its fresh init.
        w = state.get("head_unit_op.out.weight")
        if w is not None and w.shape[0] == 44:
            state["head_unit_op.out.weight"] = torch.cat(
                [w, torch.zeros(1, w.shape[1])])
            b = state["head_unit_op.out.bias"]
            state["head_unit_op.out.bias"] = torch.cat(
                [b, torch.full((1,), -20.0)])
        try:
            model = KfarmJointNet(ModelConfig(arch="joint", embed_dim=128,
                                              depth=4, n_heads=8))
            miss = model.load_state_dict(state, strict=False)
        except RuntimeError:
            model = KfarmJointNet(ModelConfig(arch="joint", embed_dim=128,
                                              depth=4, n_heads=8,
                                              aux_margin=False))
            miss = model.load_state_dict(state, strict=False)
        bad = [k for k in miss.missing_keys
               if not k.startswith("head_unit_target.")]
        assert not bad and not miss.unexpected_keys, (miss, bad)
    model.eval()
    return model, is_v2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--envs", type=int, default=8)
    ap.add_argument("--frac", type=float, default=0.0)
    ap.add_argument("--animals", type=int, default=3)
    ap.add_argument("--quads", type=int, default=2)
    ap.add_argument("--wheat", type=int, default=20)
    ap.add_argument("--money", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    model, is_v2 = load_model(args.ckpt)
    env = TorchVecEnv(args.envs, device="cpu",
                      obs_mode="v2" if is_v2 else "joint",
                      market_mode="fast", compile_unit=False,
                      compile_obs=False, compile_step=False,
                      start_endowment_frac=args.frac,
                      start_endowment_animals=args.animals,
                      start_endowment_quads=args.quads,
                      start_endowment_wheat=args.wheat,
                      start_endowment_money=args.money)
    env.reset()
    N = args.envs

    a_first = env.a_first.long()
    a_int = env.a_int.long()
    a_cap = env.a_maxheld.long()
    cheapest = int(env.a_cost.min())

    c = {k: 0.0 for k in (
        "animal_days", "fed_days", "cared_days", "care_unfed_days",
        "deaths", "death_yield_lost", "delivered", "cap_lost", "bonus_wiped",
        "collected", "held_unit_steps", "anim_tile_steps", "atcap_steps",
        "buys", "shed_pickups", "placements",
        "attempt_units", "attempt_steps", "afford_steps", "steps",
        "endowed_day0",
        # sqrt-coasting + melt-window instruments (2026-08-26):
        "ahead_steps", "behind_steps", "ahead_srev", "behind_srev")}
    buy_day = [0.0] * 30            # executed animal buys by game day

    def snap():
        return {
            "anim": env.animal.clone(), "yield": env.yieldu.clone(),
            "tend": env.tended.clone(), "care": env.cared.clone(),
            "bonus": env.bonus.clone(), "day0": env.day0.clone(),
            "shed": env.shed.clone(), "money": env.money.clone(),
            "day": env._day_t.clone(),
            "carried_anim": env.uinv[:, :, :, NP:].clone(),  # per-unit: a
            # same-step pickup(A)+place(B) must not net out
        }

    pre = snap()
    c["endowed_day0"] = float((pre["anim"] > 0).sum())
    end_money = None

    with torch.no_grad():
        for t in range(env.episode_steps):
            o, m = env._observe()
            out = model.act(o, m)
            # proposed buys (commit-level, before engine clamping)
            if is_v2:
                g = out.actions["animal_gate"].reshape(N * 2, NA)
                amt = out.actions["animal_amount"].reshape(N * 2, NA)
                att = (g * amt).sum(-1).float()
            else:
                att = out.actions["buy_animal"].reshape(N * 2, NA).sum(-1).float()
            c["attempt_units"] += float(att.sum())
            c["attempt_steps"] += float((att > 0).sum())
            c["afford_steps"] += float((pre["money"].reshape(-1) >= cheapest).sum())
            c["steps"] += N * 2

            env.step(out.actions)
            post = snap()
            if float(post["day"].min()) < float(pre["day"].min()):
                end_money = pre["money"]  # day decreased: this step's post is
                break   # a NEW episode (terminal auto-reset) — excluded from
                # every diff. Detected by state, not by assumed step index.

            is_a_pre = pre["anim"] > 0
            is_a_post = post["anim"] > 0
            rolled = (post["day"] != pre["day"]).view(N, 1, 1)

            # funnel: market -> shed -> hands -> tile
            step_buys = (post["shed"][:, :, NP:]
                         - pre["shed"][:, :, NP:]).clamp(min=0).sum()
            c["buys"] += float(step_buys)
            d0 = int(pre["day"].min())
            if 0 <= d0 < 30:
                buy_day[d0] += float(step_buys)
            # when-ahead vs when-behind activity (sqrt-coasting tell):
            # margin sign per env from pre-step money, seat 0 vs 1
            lead = (pre["money"][:, 0] > pre["money"][:, 1])
            sold = (pre["shed"][:, :, :NP].to(torch.float64)
                    - post["shed"][:, :, :NP].to(torch.float64)).clamp(min=0).sum(-1)
            for side, mask in (("ahead", lead), ("behind", ~lead)):
                rows = torch.stack([mask, ~mask], 1)  # seat0 leads -> seat0 ahead
                c[f"{side}_steps"] += float(rows.sum())
                c[f"{side}_srev"] += float(sold[rows].sum())
            c["shed_pickups"] += float((post["carried_anim"]
                                        - pre["carried_anim"]).clamp(min=0).sum())
            c["placements"] += float((~is_a_pre & is_a_post).sum())

            # standing-stock exposure
            c["anim_tile_steps"] += float(is_a_pre.sum())
            c["held_unit_steps"] += float(pre["yield"][is_a_pre].sum())
            ai = (pre["anim"] - 1).clamp(min=0)
            cap = a_cap[ai.reshape(-1)].reshape_as(ai)
            c["atcap_steps"] += float((is_a_pre
                                       & (pre["yield"] >= cap)).sum())

            # collection: tile yield falling on a surviving animal tile
            fell = (pre["yield"] - post["yield"]).clamp(min=0)
            c["collected"] += float(fell[is_a_pre & is_a_post].sum())

            if rolled.any():
                r = rolled.expand_as(is_a_pre)
                a_r = is_a_pre & r
                c["animal_days"] += float(a_r.sum())
                fed = a_r & pre["tend"]
                c["fed_days"] += float(fed.sum())
                c["cared_days"] += float((fed & pre["care"]).sum())
                c["care_unfed_days"] += float((a_r & pre["care"]
                                               & ~pre["tend"]).sum())
                died = a_r & ~is_a_post
                c["deaths"] += float(died.sum())
                c["death_yield_lost"] += float(pre["yield"][died].sum())

                surv = a_r & is_a_post
                dsf = (pre["day"].view(N, 1, 1) + 1 - pre["day0"]
                       - a_first[ai.reshape(-1)].reshape_as(ai))
                aint = a_int[ai.reshape(-1)].reshape_as(ai).clamp(min=1)
                is_dday = surv & (dsf >= 0) & (dsf % aint == 0)
                rose = (post["yield"] - pre["yield"]).clamp(min=0)
                c["delivered"] += float(rose[surv].sum())
                b_app = torch.where(pre["tend"], pre["bonus"],
                                    torch.zeros_like(pre["bonus"]))
                potential = torch.where(is_dday & pre["tend"],
                                        1.0 + b_app,
                                        torch.zeros_like(b_app))
                c["cap_lost"] += float((potential - rose.float())
                                       .clamp(min=0)[is_dday & pre["tend"]].sum())
                c["bonus_wiped"] += float(pre["bonus"][is_dday
                                                       & ~pre["tend"]].sum())
            pre = post

    if end_money is None:
        end_money = pre["money"]
    days = c["animal_days"]
    ats = c["anim_tile_steps"]
    print(f"ckpt={args.ckpt} arch={'v2' if is_v2 else 'v1'} envs={N} "
          f"frac={args.frac} animals={args.animals} quads={args.quads} "
          f"wheat={args.wheat} money={args.money}")
    print(f"endowed day-0 animal tiles (both seats): {c['endowed_day0']:.0f}")
    print(f"ACQUIRE  proposed buy commits: {c['attempt_steps']:.0f} steps "
          f"({c['attempt_units']:.0f} units) | affordable seat-steps: "
          f"{c['afford_steps']:.0f}/{c['steps']:.0f} | EXECUTED buys: "
          f"{c['buys']:.0f} | shed->hand pickups: {c['shed_pickups']:.0f} | "
          f"placements: {c['placements']:.0f}")
    if days:
        print(f"HUSBAND  animal-days: {days:.0f} | fed: "
              f"{c['fed_days'] / days:.1%} | cared(of fed): "
              f"{c['cared_days'] / max(c['fed_days'], 1):.1%} | care-wasted-"
              f"unfed days: {c['care_unfed_days']:.0f}")
        print(f"LOSSES   deaths: {c['deaths']:.0f} "
              f"({c['deaths'] / days:.2%}/animal-day) | yield lost to death: "
              f"{c['death_yield_lost']:.0f} | cap-overflow lost: "
              f"{c['cap_lost']:.0f} | bonus wiped: {c['bonus_wiped']:.0f}")
        print(f"COLLECT  delivered: {c['delivered']:.0f} | collected: "
              f"{c['collected']:.0f} ({c['collected'] / max(c['delivered'], 1):.1%})"
              f" | avg held/tile: {c['held_unit_steps'] / max(ats, 1):.2f} | "
              f"at-cap: {c['atcap_steps'] / max(ats, 1):.1%} of tile-steps")
    else:
        print("HUSBAND  no animal-days (nothing owned, nothing endowed)")
    print(f"MONEY    end mean: {float(end_money.mean()):.0f} | end max: "
          f"{float(end_money.max()):.0f}")
    if c["ahead_steps"] and c["behind_steps"]:
        a = c["ahead_srev"] / c["ahead_steps"]
        b = c["behind_srev"] / c["behind_steps"]
        print(f"COAST    sell-units/step when AHEAD: {a:.3f} | when BEHIND: "
              f"{b:.3f} | ratio {a / max(b, 1e-9):.2f} (<1 = leader coasts)")
    if sum(buy_day) > 0:
        wk = [sum(buy_day[i:i + 7]) for i in range(0, 28, 7)]
        print(f"BUY-DAY  by week: {[round(w) for w in wk]} | last buy day: "
              f"{max(i for i, v in enumerate(buy_day) if v > 0)}")


if __name__ == "__main__":
    main()

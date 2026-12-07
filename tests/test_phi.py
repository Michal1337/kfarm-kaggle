"""phi invariants.

phi is the shaping potential. It is NOT game state, so scripts/parity_torch_env.py
cannot see it: parity compares farms/privates/market/town against the python
engine, and the engine has no phi to compare against. Every phi bug this project
has hit was therefore found by argument rather than by test:
  - stock marked at units x quote, so every SALE booked a loss
  - carried items uncounted, so PICKUP destroyed an item's value
  - the care bonus unvalued, so the highest-leverage animal action paid nothing
  - pending deliveries priced at quote, so DELIVERING lost value
This file exists so the next one is caught by running it.

The invariants are engine-free: they only assert phi is a self-consistent
valuation. CPU, seconds.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch

from kfarm.constants import ANIMALS, PRODUCTS
from kfarm.rl import spec
from kfarm.rl.torch_env import (TorchVecEnv, K_PASTURE, K_COOP,
                                NP, NC, NA, U)

A = list(ANIMALS)
FAILS = []


def check(name, ok, detail=""):
    print(("  PASS  " if ok else "  FAIL  ") + name + ("" if ok else "   " + detail))
    if not ok:
        FAILS.append(name)


def mk(liq=True, **kw):
    e = TorchVecEnv(n_envs=2, device="cpu", market_mode="fast", obs_mode="joint",
                    phi_liquid=liq, **kw)
    e.reset()
    return e


def phi(e):
    return e._phi(melt=False)[0, 0].item()


def blank(e):
    rows, d = 2 * e.N, e.device
    z = lambda *s: torch.zeros(*s, dtype=torch.long, device=d)
    return {"unit_op": torch.full((rows, U), spec.OP_PASS, dtype=torch.long, device=d),
            "unit_target": z(rows, U), "unit_qty": z(rows, U), "sell": z(rows, NP),
            "buy": z(rows, 2), "buy_seed": z(rows, NC), "buy_animal": z(rows, NA),
            "hire": z(rows, 1), "land": z(rows, 1)}


def place(e, name, tile, day0=0, day=0, held=0, bonus=0, cared=False, fed=False):
    a = ANIMALS[name]
    e.kind[:, 0, tile] = K_COOP if a["structure"] == "COOP" else K_PASTURE
    e.animal[:, 0, tile] = A.index(name) + 1
    e.day0[:, 0, tile] = day0
    e.yieldu[:, 0, tile] = held
    e.bonus[:, 0, tile] = bonus
    e.cared[:, 0, tile] = cared
    e.tended[:, 0, tile] = fed
    e._day_t[:] = day


def rand_actions(env, g):
    rows, d = 2 * env.N, env.device
    z = lambda *s: torch.zeros(*s, dtype=torch.long, device=d)
    ri = lambda hi, *s: torch.randint(0, hi, s, generator=g, device=d, dtype=torch.long)
    return {"unit_op": ri(spec.N_OPS, rows, U),
            "unit_target": ri(spec.N_TILE_TOKENS, rows, U),
            "unit_qty": ri(12, rows, U),
            "sell": ri(25, rows, NP),
            "buy": ri(6, rows, 2),
            "buy_seed": ri(12, rows, NC),
            "buy_animal": ri(3, rows, NA),
            "hire": z(rows, 1), "land": z(rows, 1)}


def test_monotone():
    print("\n[1] more of a good is never worth less")
    for liq in (False, True):
        tag = "liquid" if liq else "quote "
        for item in ("WHEAT", "MILK", "FERTILIZER"):
            idx = PRODUCTS.index(item)
            vals = []
            for n in (0, 1, 5, 40, 200):
                e = mk(liq)
                e.shed[:, 0, idx] = n
                vals.append(phi(e))
            check("%s shed %-11s monotone" % (tag, item),
                  all(b >= a for a, b in zip(vals, vals[1:])), str(vals))
        vals = []
        for n in (0, 1, 3, 6):
            e = mk(liq)
            place(e, "COW", 55, day=8, held=n)
            vals.append(phi(e))
        check("%s held produce on animal monotone" % tag,
              all(b >= a for a, b in zip(vals, vals[1:])), str(vals))
        vals = []
        for n in (0, 1, 2, 5):
            e = mk(liq)
            for i in range(n):
                place(e, "COW", 40 + i, day=8)
            vals.append(phi(e))
        check("%s more animals monotone" % tag,
              all(b >= a for a, b in zip(vals, vals[1:])), str(vals))
        vals = []
        for n in (0, 2, 5, 10):
            e = mk(liq)
            e.seeds[:, 0, 0] = n
            vals.append(phi(e))
        check("%s more seeds monotone" % tag,
              all(b >= a for a, b in zip(vals, vals[1:])), str(vals))


def test_depth():
    print("\n[2] market depth: N units fetch LESS than N x one unit (liquid phi)")
    for item in ("WHEAT", "MILK", "STRAWBERRY"):
        idx = PRODUCTS.index(item)
        bare = phi(mk(True))
        e1 = mk(True)
        e1.shed[:, 0, idx] = 1
        one = phi(e1) - bare
        eN = mk(True)
        eN.shed[:, 0, idx] = 100
        many = phi(eN) - bare
        check("%-11s 100 units worth less than 100 x 1" % item,
              many < 100 * one, "100u=%.0f  100x1u=%.0f" % (many, 100 * one))
    per = []
    for n in (1, 5, 10):
        e = mk(True)
        for i in range(n):
            place(e, "COW", 40 + i, day=8, bonus=5)
        per.append((phi(e) - 3000) / n)
    check("pending deliveries priced with depth",
          per[0] > per[1] > per[2], "per-cow %s" % [round(x) for x in per])


def test_neutral_swaps():
    print("\n[3] moving a good between places must not change phi")
    WHEAT = PRODUCTS.index("WHEAT")
    COW_ITEM = NP + A.index("COW")
    for liq in (False, True):
        tag = "liquid" if liq else "quote "
        e = mk(liq)
        e.shed[:, :, WHEAT] = 20
        before = phi(e)
        e.uinv[:, 0, 0, WHEAT] = 20
        e.shed[:, 0, WHEAT] = 0
        check("%s shed -> carried (wheat)" % tag, abs(phi(e) - before) < 1e-6,
              "%.2f -> %.2f" % (before, phi(e)))

        e = mk(liq)
        e.shed[:, :, COW_ITEM] = 1
        before = phi(e)
        e.uinv[:, 0, 0, COW_ITEM] = 1
        e.shed[:, 0, COW_ITEM] = 0
        check("%s shed -> carried (cow)" % tag, abs(phi(e) - before) < 1e-6,
              "%.2f -> %.2f" % (before, phi(e)))

        e = mk(liq)
        e.uinv[:, 0, 0, COW_ITEM] = 1
        carried = phi(e)
        e2 = mk(liq)
        place(e2, "COW", 55, day0=0, day=0)
        check("%s carried cow -> placed cow" % tag, abs(phi(e2) - carried) < 1e-6,
              "%.2f -> %.2f" % (carried, phi(e2)))

        e5 = mk(liq)
        place(e5, "COW", 55, day0=0, day=8, held=5)
        e6 = mk(liq)
        place(e6, "COW", 55, day0=0, day=8, held=6)
        check("%s delivering produce is neutral" % tag,
              abs(phi(e6) - phi(e5)) < 1.0,
              "held5=%.0f held6=%.0f" % (phi(e5), phi(e6)))


def test_caps():
    print("\n[4] the game's caps are respected")
    cap = ANIMALS["COW"]["max_held"]
    base = None
    for b in (0, 1, 3, 9, 50):
        e = mk(True)
        place(e, "COW", 55, day=8, held=cap, bonus=b)
        v = phi(e)
        if base is None:
            base = v
        check("care bonus %-2d pays nothing at hold cap" % b,
              abs(v - base) < 1e-6, "%.2f vs %.2f" % (v, base))
    e = mk(True)
    place(e, "COW", 55, day=8, held=0, bonus=99)
    e2 = mk(True)
    place(e2, "COW", 55, day=8, held=0, bonus=cap - 1)
    check("care bonus cannot exceed cap headroom",
          abs(phi(e) - phi(e2)) < 1e-6,
          "b=99 -> %.0f, b=cap-1 -> %.0f" % (phi(e), phi(e2)))


def test_terminal_is_money():
    print("\n[5] a FULL EPISODE of reward must telescope to the final MONEY gap")
    print("    (the terminal override lives in the reward emitter, not _phi:")
    print("     phi_now = where(done, money, _phi()) -- this checks it end to end)")
    for melt in (720, 0):
        env = TorchVecEnv(n_envs=4, device="cpu", market_mode="fast",
                          obs_mode="joint", reward_mode="margin_econ",
                          margin_econ_symlog=True, margin_econ_pot="sqrt",
                          econ_melt_turns=melt, margin_econ_beta=0.0,
                          margin_econ_gap_coef=1.0, margin_econ_sign_coef=0.0,
                          value_land=True, phi_liquid=True)
        env.reset()
        g = torch.Generator(device="cpu").manual_seed(5)

        def gappot(vals):
            return env._gap_pot((vals / 1000.0).float()).to(torch.float64)

        p0 = gappot(env._phi()[:, 0] - env._phi()[:, 1]).clone()
        tot = torch.zeros(env.N, dtype=torch.float64)
        for t in range(env.episode_steps - 1):
            money_before = env.money.clone()
            _, _, r, dones, _ = env.step(rand_actions(env, g))
            tot += r.reshape(env.N, -1)[:, 0].to(torch.float64)
            if bool(dones.any()):
                final_money = money_before
                break
        target = gappot(final_money[:, 0] - final_money[:, 1]) - p0
        err = (tot - target).abs().max().item()
        check("econ_melt_turns=%-3d episode telescopes to final money" % melt,
              err < 1e-4, "max err %.3e" % err)


def test_own_term_terminal():
    print("\n[5b] what the OWN-wealth term telescopes to")
    print("     own_src=wealth uses _phi_raw() at the bell too, so that term")
    print("     optimises final WEALTH (unsold farm included), not final money.")
    e = mk(True, econ_melt_turns=0, reward_mode="margin_econ",
           margin_econ_own_src="wealth")
    e.shed[:, :, PRODUCTS.index("MILK")] = 50
    place(e, "COW", 55, day=8, held=6)
    e._step_t[:] = e.episode_steps - 1
    base = e._own_base(e._phi())[0, 0].item()
    money = e.money[0, 0].item()
    check("own_src=wealth counts assets at the bell (by design)",
          base > money + 1000,
          "own base=%.0f money=%.0f -- objective is WEALTH, Kaggle scores MONEY"
          % (base, money))


def test_no_free_lunch():
    print("\n[6] with nothing owned, idling cannot create value")
    print("    (holding STOCK may gain: the town drains the market daily and")
    print("     prices rise, which is real, so an empty farm is the clean test)")
    for liq in (False, True):
        e = mk(liq)
        before = phi(e)
        for _ in range(10):
            e.step(blank(e))
        after = phi(e)
        check(("liquid" if liq else "quote ") + " 10 idle turns, empty farm",
              abs(after - before) < 1e-6, "%.2f -> %.2f" % (before, after))
        check(("liquid" if liq else "quote ") + " empty farm phi == money",
              abs(before - e.money[0, 0].item()) < 1e-6,
              "phi=%.2f money=%.2f" % (before, e.money[0, 0].item()))


def test_telescoping():
    print("\n[7] rollout reward sum == potential difference")
    print("    (any phi is then unbiased: only credit timing moves)")
    for liq in (False, True):
        env = TorchVecEnv(n_envs=8, device="cpu", market_mode="fast",
                          obs_mode="joint", reward_mode="margin_econ",
                          margin_econ_symlog=True, margin_econ_pot="sqrt",
                          econ_melt_turns=720, margin_econ_beta=0.0,
                          margin_econ_gap_coef=1.0, value_land=True,
                          phi_liquid=liq)
        env.reset()
        for t in (44, 45, 55, 56):
            env.kind[:, :, t] = K_PASTURE
            env.animal[:, :, t] = 2
            env.day0[:, :, t] = 0
        env._phi_prev.copy_(env._phi())
        gp = ((env._phi()[:, 0] - env._phi()[:, 1]) / 1000.0).float()
        env._gap_pot_prev.copy_(env._gap_pot(gp))
        g = torch.Generator(device="cpu").manual_seed(11)

        def pot():
            gap = ((env._phi()[:, 0] - env._phi()[:, 1]) / 1000.0).float()
            return env._gap_pot(gap).to(torch.float64)

        p0 = pot().clone()
        tot = torch.zeros(env.N, dtype=torch.float64)
        for _ in range(96):
            _, _, r, _, _ = env.step(rand_actions(env, g))
            tot += r.reshape(env.N, -1)[:, 0].to(torch.float64)
        err = (tot - (pot() - p0)).abs().max().item()
        check(("liquid" if liq else "quote ") + " telescoping exact",
              err < 1e-6, "max err %.2e" % err)


if __name__ == "__main__":
    print("=" * 66)
    print("phi invariant audit")
    print("=" * 66)
    test_monotone()
    test_depth()
    test_neutral_swaps()
    test_caps()
    test_terminal_is_money()
    test_own_term_terminal()
    test_no_free_lunch()
    test_telescoping()
    print("\n" + "=" * 66)
    if FAILS:
        print("FAILED (%d): %s" % (len(FAILS), ", ".join(FAILS)))
        sys.exit(1)
    print("all phi invariants hold")

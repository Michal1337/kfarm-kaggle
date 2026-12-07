"""Where does the animal chain break? Self-play of one checkpoint under TRAINING
conditions (sampled actions, the run's exploration floor on, the run's env),
counting every link per seat from state diffs:

  buy (market -> shed) -> build structure -> pickup (shed -> hands)
  -> place (hands -> tile) -> fed / cared nights -> deliveries -> collected
  plus losses: escapes (2 unfed nights), animals left in the shed or in
  hands at the bell.

Also the policy's OWN probability of opening an animal gate (the head before
the floor is mixed in), sampled every 24 steps, against the floor's share.

Usage: animal_chain_audit.py --config cfg.yaml --ckpt path [--games 1024]
"""
import argparse
import inspect
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch

from kfarm.rl import spec
from kfarm.rl.config import TrainConfig
from kfarm.rl.ppo import resolve_device
from kfarm.rl.torch_env import TorchVecEnv, K_EMPTY, K_COOP, K_PASTURE
from roundrobin import load

NP, NA = len(spec.PRODUCT_LIST), len(spec.ANIMAL_LIST)


def build_env(cfg, n, device):
    e = cfg.env
    kw = {k: getattr(e, k) for k in (
        "reward_mode", "econ_melt_turns", "margin_econ_beta", "margin_econ_gap_coef",
        "margin_econ_own_src", "value_land", "margin_econ_symlog", "margin_econ_pot",
        "margin_econ_cap", "phi_liquid", "phi_stream_beta", "phi_tile_discount",
        "phi_stream_tiers", "phi_stream_max", "phi_manure_beta", "phi_crop_streams",
        "phi_crop_oneshot_max", "phi_crop_recur_max", "phi_first_cycle_fix",
        "phi_goods_only", "phi_animal_produce_only", "phi_crop_produce_only",
        "phi_terminal_zero", "margin_econ_sign_coef", "opp_sell_feat",
        "track_visible_cap", "mask_shed_room", "legality_masks") if hasattr(e, k)}
    sig = inspect.signature(TorchVecEnv.__init__).parameters
    kw = {k: v for k, v in kw.items() if k in sig}
    return TorchVecEnv(n, device=device, obs_mode="v2", market_mode="fast", seed=20260923,
                       compile_unit=False, compile_obs=False, compile_step=False,
                       stagger=False, **kw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--games", type=int, default=1024)
    a = ap.parse_args()
    cfg = TrainConfig.from_yaml(a.config)
    dev = resolve_device(cfg.device)
    net = load(a.ckpt, cfg, dev)
    net.explore_floor = {k: float(v) for k, v in (cfg.ppo.explore_floor or {}).items()}
    print("checkpoint %s, floor %s" % (a.ckpt, net.explore_floor or "off"))
    G = a.games
    env = build_env(cfg, G, dev)
    c = {k: torch.zeros(G, 2, dtype=torch.float64, device=dev) for k in (
        "bought", "built", "picked", "placed", "anim_nights", "fed", "cared", "escaped",
        "deliveries", "delivered", "collected", "raw_gate", "raw_n")}
    by_species = torch.zeros(G, 2, NA, dtype=torch.float64, device=dev)
    first_buy = torch.full((G, 2), 99.0, dtype=torch.float64, device=dev)
    first_place = torch.full((G, 2), 99.0, dtype=torch.float64, device=dev)
    day = {"d": 0}

    orig_market = env._process_market

    def market(*args, **kw):
        before = env.shed[:, :, NP:].clone()
        out = orig_market(*args, **kw)
        got = (env.shed[:, :, NP:] - before).clamp(min=0).double()
        by_species.add_(got)
        n = got.sum(-1)
        c["bought"].add_(n)
        first_buy.copy_(torch.where((n > 0) & (first_buy > 90), torch.full_like(first_buy, day["d"]), first_buy))
        return out

    orig_units = env._unit_phase

    def units(act):
        kind0 = env.kind.clone()
        anim0 = env.animal.clone()
        shed0 = env.shed[:, :, NP:].clone()
        out = orig_units(act)
        built = ((kind0 == K_EMPTY) & ((env.kind == K_COOP) | (env.kind == K_PASTURE))).sum(-1).double()
        placed = ((anim0 == 0) & (env.animal > 0)).sum(-1).double()
        picked = (shed0 - env.shed[:, :, NP:]).clamp(min=0).sum(-1).double()
        c["built"].add_(built)
        c["placed"].add_(placed)
        c["picked"].add_(picked)
        first_place.copy_(torch.where((placed > 0) & (first_place > 90), torch.full_like(first_place, day["d"]), first_place))
        return out

    orig_eod = env._end_of_day

    def eod(dayt, events=None):
        anim0 = env.animal.clone()
        fed = env.tended.clone()
        cared = env.cared.clone()
        held = env.yieldu.clone()
        out = orig_eod(dayt, events)
        is_a = anim0 > 0
        alive = is_a & (env.animal > 0)
        c["anim_nights"].add_(is_a.sum(-1).double())
        c["fed"].add_((is_a & fed).sum(-1).double())
        c["cared"].add_((is_a & fed & cared).sum(-1).double())
        c["escaped"].add_((is_a & ~alive).sum(-1).double())
        rose = (env.yieldu - held).clamp(min=0) * alive
        c["delivered"].add_(rose.sum(-1).double())
        c["deliveries"].add_((rose > 0).sum(-1).double())
        return out

    env._process_market = market
    env._unit_phase = units
    env._end_of_day = eod

    obs, masks = env.reset()
    with torch.no_grad():
        # stop one step short of the final one: that step resets the env,
        # and the end-of-game counts below need the last state
        for t in range(env.episode_steps - 2):
            day["d"] = t // 24
            yield0 = env.yieldu.clone()
            anim_tile = env.animal > 0
            out = net.act(obs, masks, deterministic=False)
            if t % 24 == 12:
                floor = net.explore_floor
                net.explore_floor = {}
                _, _, _, _, logp = net.evaluate_actions(obs, masks, out.actions, out.used)
                net.explore_floor = floor
                p_on = logp["animal_gate"][..., 1].float().exp().sum(-1)       # [2G], any species
                c["raw_gate"].add_(p_on.view(G, 2).double())
                c["raw_n"].add_(1.0)
            obs, masks, _, _, _ = env.step(out.actions)
            fell = (yield0 - env.yieldu).clamp(min=0) * anim_tile * (env.animal > 0)
            c["collected"].add_(fell.sum(-1).double())
        shed_left = env.shed[:, :, NP:].sum(-1).double()
        hands_left = env.uinv[:, :, :, NP:].sum((2, 3)).double()
        alive_end = (env.animal > 0).sum(-1).double()
    m = lambda x: float(x.mean())
    print("\nper seat per game (%d games x 2 seats), sampled play, floor as trained" % G)
    print("  animals bought          %.2f   (goose/cow/sheep: %s)" % (m(c["bought"]), [round(float(v), 2) for v in by_species.mean((0, 1))]))
    print("  structures built        %.2f" % m(c["built"]))
    print("  picked up from shed     %.2f" % m(c["picked"]))
    print("  placed on a tile        %.2f" % m(c["placed"]))
    print("  alive at the bell       %.2f" % m(alive_end))
    print("  escaped (2 unfed nights) %.2f" % m(c["escaped"]))
    print("  left in shed at bell    %.2f   in hands at bell %.2f" % (m(shed_left), m(hands_left)))
    an = max(m(c["anim_nights"]), 1e-9)
    print("  animal-nights           %.1f   fed %.1f%%   cared of fed %.1f%%" % (an, 100 * m(c["fed"]) / an, 100 * m(c["cared"]) / max(m(c["fed"]), 1e-9)))
    print("  deliveries              %.2f   units %.1f   collected %.1f" % (m(c["deliveries"]), m(c["delivered"]), m(c["collected"])))
    fb = first_buy[first_buy < 90]
    fp = first_place[first_place < 90]
    print("  seats that bought %.1f%% (first buy day %.1f)   placed %.1f%% (first place day %.1f)" % (
        100 * float((first_buy < 90).double().mean()), float(fb.mean()) if fb.numel() else float("nan"),
        100 * float((first_place < 90).double().mean()), float(fp.mean()) if fp.numel() else float("nan")))
    raw = c["raw_gate"] / c["raw_n"].clamp(min=1)
    fl = net.explore_floor.get("animal_gate", 0.0)
    print("  policy's OWN P(open any animal gate) per turn %.5f   vs floor's share %.5f (3 species x eps/2)" % (m(raw), 3 * fl / 2))
    print("AUDIT DONE")


if __name__ == "__main__":
    main()

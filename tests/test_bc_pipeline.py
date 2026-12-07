"""BC pipeline regression: rebuild a real ladder episode through the fixed
builder and check the label semantics that the 2026-09 audit found broken.

Uses runs/bc_data/98009264.json (a 100k-vs-100k ladder game kept in the
repo for exactly this purpose); skipped when the file is absent. Truncated
to MAX_STEPS turns so the whole module stays well under a minute on CPU.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

EP = ROOT / "runs" / "bc_data" / "98009264.json"
MAX_STEPS = 480          # 20 days: many midnights, many sells

pytestmark = pytest.mark.skipif(not EP.exists(), reason="ladder episode not present")

from kfarm.rl import spec  # noqa: E402
from kfarm.rl.bc_lift import lift_episode_units, lift_farm, intent_memory  # noqa: E402
from kfarm.rl.net import C_READER, C_UNIT2  # noqa: E402

U = spec.MAX_UNITS
NP = len(spec.PRODUCT_LIST)


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    from build_bc_dataset2 import build_episode, episode_v1_labels
    from kfarm.rl.torch_env import TorchVecEnv
    env = TorchVecEnv(1, device="cpu", obs_mode="v2", market_mode="fast",
                      compile_unit=False, compile_obs=False, compile_step=False)
    env.reset()
    out = tmp_path_factory.mktemp("shards")
    T = build_episode(env, str(EP), str(out), 0.0, max_steps=MAX_STEPS)
    assert T == MAX_STEPS
    shard = torch.load(out / "98009264.pt", map_location="cpu", weights_only=False)
    steps = json.load(open(EP, encoding="utf-8"))["steps"]
    v1, tiles, quads = episode_v1_labels(steps, T)
    lifts = [lift_episode_units(v1[s], tiles[s]) for s in (0, 1)]
    return {"shard": shard, "T": T, "v1": v1, "tiles": tiles, "quads": quads,
            "lifts": lifts}


def test_builds_with_v3_keys_and_shapes(built):
    sh, T = built["shard"], built["T"]
    obs = sh["obs"]
    assert obs["units"].shape == (T, 2, U, C_UNIT2)
    assert obs["readers"].shape == (T, 2, NP, C_READER)
    assert obs["unit_last_verb"].shape == (T, 2, U)
    assert obs["unit_last_verb"].dtype == torch.int64
    assert obs["unit_tile"].dtype == torch.int64
    assert obs["unit_active"].dtype == torch.bool
    assert sh["unit_loss_mask"].shape == (T, 2, U)
    assert sh["sell_loss_mask"].shape == (T, 2, NP)
    assert sh["unit_loss_mask"].dtype == torch.bool
    assert sh["meta"]["obs_version"] == 3
    assert sh["meta"]["winner"] in (-1, 0, 1)
    for k in ("unit_gate", "unit_verb", "unit_target", "unit_amount",
              "sell_gate", "sell_amount", "hire", "land_stage"):
        assert sh["labels"][k].shape[:2] == (T, 2)


def test_no_synthetic_label_crosses_midnight(built):
    T = built["T"]
    day = (np.arange(T) // 24)[:, None]
    crossed_new = crossed_old = synthetic = 0
    for s in (0, 1):
        src = built["lifts"][s]["unit_intent_src"]
        syn = src >= 0
        synthetic += int(syn.sum())
        crossed_new += int(((src // 24) != day)[syn].sum())
        # the pre-fix rule (no reset) on the same data must still cross
        old = lift_episode_units(built["v1"][s], built["tiles"][s],
                                 turns_per_day=10 ** 9)["unit_intent_src"]
        crossed_old += int(((old // 24) != day)[old >= 0].sum())
    assert synthetic > 0
    assert crossed_new == 0
    assert crossed_old > 0, "test would not bite: no cross-day intents in the window"


def test_intent_memory_matches_env_update_rule(built):
    sh, T = built["shard"], built["T"]
    for s in (0, 1):
        lf = built["lifts"][s]
        lg, lv, lt, ls = intent_memory(lf["unit_gate"], lf["unit_verb"], lf["unit_target"])
        active = sh["unit_active"][:, s].numpy()
        want = np.where((lg > 0) & active, lv + 1, 0)
        got = sh["obs"]["unit_last_verb"][:, s].numpy()
        assert (got == want).all()
        # streak channel (last unit feature) grows past 1 somewhere: repeats exist
        streak_ch = sh["obs"]["units"][:, s, :, spec.C_UNIT + 4].float().numpy()
        assert (ls > 1).any() and (streak_ch > np.log1p(1.0) / np.log1p(8.0) + 1e-3).any()
    # first observation carries no memory at all
    assert int(sh["obs"]["unit_last_verb"][0].sum()) == 0


def test_tracker_ran_between_hydrations(built):
    sh = built["shard"]
    est = sh["obs"]["readers"][..., 7].float()      # obs v3 opponent-holdings estimate
    assert est[0].abs().sum() == 0                  # nothing known at t=0
    assert (est[24:] > 0).any()                     # something inferred after day 0


def test_sell_over_orders_are_clamped_not_erased(built):
    sh, T = built["shard"], built["T"]
    stock = sh["masks"]["sell_upper"]               # [T,2,NP] pre-turn shed stock
    lab_g, lab_a = sh["labels"]["sell_gate"], sh["labels"]["sell_amount"]
    n_over = n_probe = 0
    for t in range(T):
        for s in (0, 1):
            raw = lift_farm(built["v1"][s][t], int(built["quads"][t, s]))
            for j in range(NP):
                if int(raw["sell_gate"][j]) == 0:
                    assert int(lab_g[t, s, j]) == 0
                    continue
                st = int(stock[t, s, j]); a = int(raw["sell_amount"][j])
                if st > 0:
                    assert int(lab_g[t, s, j]) == 1, (t, s, j)
                    assert int(lab_a[t, s, j]) == min(a, st), (t, s, j)
                    assert bool(sh["sell_loss_mask"][t, s, j])
                    n_over += int(a > st)
                else:
                    assert int(lab_g[t, s, j]) == 0
                    n_probe += 1
    assert n_over > 0, "no over-orders in window; test would not bite"
    assert n_probe > 0


def test_loss_masks_are_false_exactly_on_legalised_rows(built):
    sh, T = built["shard"], built["T"]
    lab = sh["labels"]; m = sh["masks"]
    g, v, tg = lab["unit_gate"], lab["unit_verb"], lab["unit_target"]
    ok_v = m["unit_verb"].gather(3, v.unsqueeze(-1)).squeeze(-1)
    ok_t = m["tile_verb"].gather(2, v.unsqueeze(-1).expand(-1, -1, -1, 100)) \
        .gather(3, tg.unsqueeze(-1)).squeeze(-1)
    illegal = (g > 0) & ~(ok_v & ok_t)
    unresolved = torch.stack([torch.as_tensor(built["lifts"][s]["unit_unresolved"])
                              for s in (0, 1)], 1)
    want = ~(illegal | unresolved)
    assert torch.equal(sh["unit_loss_mask"], want)
    assert int(illegal.sum()) > 0 and int(unresolved.sum()) > 0
    # gate labels are the expert's, never converted to idle
    for s in (0, 1):
        assert torch.equal(g[:, s], torch.as_tensor(built["lifts"][s]["unit_gate"]))
    # sell mask: False only for empty-shed sells (drop-then-sell), stored gate 0
    slm = sh["sell_loss_mask"]
    stock = m["sell_upper"]
    assert bool(slm[stock > 0].all())
    off = ~slm
    assert int(off.sum()) > 0
    assert int(lab["sell_gate"][off].sum()) == 0
    assert int(stock[off].sum()) == 0

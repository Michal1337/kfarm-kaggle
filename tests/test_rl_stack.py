"""RL stack tests. Run: python tests/test_rl_stack.py  (or pytest tests/)

Covers:
  1. mask soundness  — every op the mask marks legal actually mutates engine
                       state when executed alone (PASS excluded by design)
  2. grounding       — market order cap, sell ordering, PLANT deconfliction
  3. logistic head   — normalization, truncation, sampling support, entropy
  4. model           — act/evaluate_actions log-prob consistency, shapes
  5. smoke train     — 3 PPO updates end-to-end, finite losses, checkpoint io
"""

import copy
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kfarm.agents import AGENTS
from kfarm.engine import Engine
from kfarm.rl import spec
from kfarm.rl.config import TrainConfig, EnvConfig, PPOTrainConfig
from kfarm.rl.net import ModelConfig, logistic_mixture_grid_logp
from kfarm.rl.ppo import PPOTrainer, obs_to_torch, masks_to_torch


def _snapshot(engine, player):
    return (
        copy.deepcopy(engine.farms[player]),
        copy.deepcopy(engine.privates[player]),
    )


def test_mask_soundness(seeds=(3, 17), turns=120, ops_per_turn=12):
    """Every mask-legal non-PASS op must change farm/private state when applied alone."""
    rng = np.random.default_rng(0)
    checked = 0
    for seed in seeds:
        eng = Engine(seed=seed)
        agents = [AGENTS["exerciser"], AGENTS["exerciser"]]
        for _ in range(turns):
            for player in range(2):
                masks = spec.compute_masks(eng, player)
                me = eng.farms[player]
                n_units = 1 + len(me["hands"])
                for u in range(n_units):
                    legal = np.flatnonzero(masks["unit_op"][u])
                    sample = rng.choice(legal, size=min(ops_per_turn, len(legal)),
                                        replace=False)
                    for op in sample:
                        if op == spec.OP_PASS:
                            continue
                        probe = copy.deepcopy(eng)
                        before = _snapshot(probe, player)
                        act = {
                            "unit_op": np.full(spec.MAX_UNITS, spec.OP_PASS),
                            # qty=1: exact-n 0 would make PICKUP/PLACE a
                            # legitimate no-op and break the soundness check
                            "unit_qty": np.ones(spec.MAX_UNITS, dtype=int),
                            "sell": np.zeros(spec.N_PRODUCT_TOKENS, dtype=int),
                            "buy": np.zeros(len(spec.BUYABLE), dtype=int),
                            "buy_seed": np.zeros(len(spec.CROP_LIST), dtype=int),
                            "buy_animal": np.zeros(len(spec.ANIMAL_LIST), dtype=int),
                            "hire": np.zeros(1, dtype=int),
                            "land": np.zeros(1, dtype=int),
                            # GOTO needs a destination; default 0 would be a
                            # legitimate no-op for a unit already standing there
                            "unit_target": np.zeros(spec.MAX_UNITS, dtype=int),
                        }
                        act["unit_op"][u] = op
                        if op == spec._GOTO:
                            pos = ([me["farmer"]] + list(me["hands"]))[u]
                            here = int(pos[1]) * 10 + int(pos[0])
                            act["unit_target"][u] = (here + 1) % spec.N_TILE_TOKENS
                        engine_action = spec.ground_actions(probe, player, act)
                        # apply only the unit action (no market, no turn advance)
                        from kfarm.engine import _apply_unit_action
                        unit_ops = [engine_action["farmer"]] + engine_action["hands"]
                        _apply_unit_action(
                            probe.farms[player], probe.privates[player], u,
                            unit_ops[u], probe.board_size,
                            probe.t // probe.turns_per_day, probe.turns_per_day,
                            probe.shed_capacity)
                        after = _snapshot(probe, player)
                        assert before != after, (
                            f"seed={seed} t={eng.t} p={player} u={u} op={op}: "
                            f"mask said legal but op was a no-op")
                        checked += 1
            obs = eng.observe_all()
            eng.step([agents[0](obs[0]), agents[1](obs[1])])
    print(f"  mask soundness: {checked} legal ops verified state-changing")


def test_grounding():
    eng = Engine(seed=1)
    player = 0
    eng.privates[player]["shed"].update(
        {"WHEAT": 40, "CARROT": 10, "EGG": 5, "MELON": 3, "MILK": 2,
         "WOOL": 2, "TOMATO": 4, "STRAWBERRY": 6, "FERTILIZER": 9})
    eng.farms[player]["money"] = 9999.0
    act = {
        "unit_op": np.full(spec.MAX_UNITS, spec.OP_PASS),
        "unit_qty": np.zeros(spec.MAX_UNITS, dtype=int),
        "sell": np.array([40, 10, 4, 6, 3, 5, 2, 2, 9]),   # all products
        "buy": np.array([5, 5]),                           # 16 wheat, 16 fert
        "buy_seed": np.array([4, 0, 0, 0, 2]),             # 8 wheat seed, 2 melon
        "buy_animal": np.array([2, 0, 1]),                 # 2 geese, 1 sheep
        "hire": np.array([3]),
        "land": np.array([1]),
    }
    grounded = spec.ground_actions(eng, player, act)
    market = grounded["market"]
    assert len(market) <= 10, market
    # strategic orders get guaranteed slots: 1 land + 3 hires + 2 animals
    # + 2 seeds + 2 buys = 10 -> zero room left for sells
    kinds = [o[0] for o in market]
    assert kinds.count("BUY_LAND") == 1 and kinds.count("HIRE") == 3, market
    assert kinds.count("BUY_ANIMAL") == 2 and kinds.count("BUY_SEED") == 2, market
    assert kinds.count("BUY_PRODUCT") == 2 and kinds.count("SELL") == 0, market
    # fewer strategic orders -> sells fill the remaining room, revenue-ordered,
    # ahead of the strategic tail so their revenue funds it
    act["hire"] = np.array([0])
    act["buy_seed"][:] = 0
    act["buy"][:] = 0
    market = spec.ground_actions(eng, player, act)["market"]
    sells = [o for o in market if o[0] == "SELL"]
    assert len(market) == 10 and len(sells) == 7, market
    assert market[:7] == sells, "sells must lead the queue"
    assert market[7:] == [["BUY_LAND"], ["BUY_ANIMAL", "GOOSE", 2],
                          ["BUY_ANIMAL", "SHEEP", 1]], market
    revenues = [o[2] * eng.market["prices"][o[1]] for o in sells]
    assert revenues == sorted(revenues, reverse=True), "sells not revenue-ordered"

    # PLANT deconfliction: 2 units want the last seed; second must PASS
    eng2 = Engine(seed=2)
    eng2.privates[0]["seeds"]["WHEAT"] = 1
    eng2.farms[0]["hands"].append([4, 3])
    eng2.privates[0]["inventories"].append({})
    act2 = {
        "unit_op": np.full(spec.MAX_UNITS, spec.OP_PASS),
        "unit_qty": np.zeros(spec.MAX_UNITS, dtype=int),
        "sell": np.zeros(spec.N_PRODUCT_TOKENS, dtype=int),
        "buy": np.zeros(len(spec.BUYABLE), dtype=int),
        "buy_seed": np.zeros(len(spec.CROP_LIST), dtype=int),
        "buy_animal": np.zeros(len(spec.ANIMAL_LIST), dtype=int),
        "hire": np.zeros(1, dtype=int),
        "land": np.zeros(1, dtype=int),
    }
    act2["unit_op"][0] = spec._PLANT0      # PLANT WHEAT
    act2["unit_op"][1] = spec._PLANT0
    g2 = spec.ground_actions(eng2, 0, act2)
    assert g2["farmer"] == ["PLANT", "WHEAT"]
    assert g2["hands"][0] == ["PASS"], g2["hands"]
    print("  grounding: order cap, sell ordering, PLANT deconfliction OK")


def test_logistic_head():
    torch.manual_seed(0)
    B, P, K = 4, spec.N_PRODUCT_TOKENS, 3
    params = torch.randn(B, P, 3 * K)
    upper = torch.randint(0, 101, (B, P))
    upper[0, 0] = 0                       # empty stock -> forced 0
    logp = logistic_mixture_grid_logp(params, upper, K, -3.0, 3.5)
    total = logp.exp().sum(-1)
    assert torch.allclose(total, torch.ones_like(total), atol=1e-4), "not normalized"
    assert logp[0, 0, 0].item() > -1e-4, "upper=0 must force count 0"
    assert logp[0, 0, 1:].max().item() < -20, "counts beyond upper must be impossible"
    grid = torch.arange(101)
    for b in range(B):
        for p in range(P):
            legal = logp[b, p].exp() > 1e-9
            assert grid[legal].max() <= upper[b, p], "mass beyond truncation"
    ent = -(logp.exp() * logp.clamp_min(-1e9)).sum(-1)
    assert (ent >= -1e-5).all()
    print("  logistic head: normalization, truncation, entropy OK")


def _batch_obs_masks(engines, device):
    obs_list = [spec.encode_obs(e, s) for e in engines for s in range(2)]
    mask_list = [spec.compute_masks(e, s) for e in engines for s in range(2)]
    obs = {k: np.stack([o[k] for o in obs_list]) for k in obs_list[0]}
    masks = {k: np.stack([m[k] for m in mask_list]) for k in mask_list[0]}
    return obs_to_torch(obs, device), masks_to_torch(masks, device)


# test_model_consistency removed with KfarmNet (v1). The equivalent
# invariants for the network we actually ship live in test_net2.py.
def test_smoke_train(tmp_dir="runs/_smoke_test"):
    torch.manual_seed(0)
    cfg = TrainConfig(
        run_name="_smoke_test",
        device="cpu",
        env=EnvConfig(n_envs=2, n_workers=0, reward_mode="margin_econ", seed0=123),
        model=ModelConfig(arch="v2", board_grid=5, embed_dim=32, depth=1,
                          n_heads=2, mlp_ratio=2.0),
        ppo=PPOTrainConfig(total_updates=3, horizon=8, minibatch_size=16,
                           warmup_updates=1, eval_every=1000,
                           checkpoint_every=1000),
    )
    trainer = PPOTrainer(cfg)
    trainer.train()
    assert trainer.update_idx == 3
    ck = trainer.run_dir / "checkpoint_final.pt"
    assert ck.exists()
    trainer2 = PPOTrainer(cfg)
    trainer2.load_checkpoint(ck)
    assert trainer2.update_idx == 3
    print("  smoke train: 3 updates + checkpoint roundtrip OK")


if __name__ == "__main__":
    test_logistic_head()
    test_grounding()
    test_mask_soundness()
    test_model_consistency()
    test_smoke_train()
    print("All RL stack tests passed.")

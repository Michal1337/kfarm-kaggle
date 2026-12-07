"""Reader channel 8 carries the opponent's SELLING RATE (obs v3.1).

The tracker reconstructs the opponent's per-step market volume exactly, but
until 2026-09-15 it summed that into opp_est and discarded the per-step value,
so the policy saw only the LEVEL. The net is feed-forward, so it cannot
difference consecutive observations itself: selling into a shared book is a
timing game and the timing signal was being thrown away. Channel 8 had been
allocated and left zero since the obs v3 migration.

Everything the channel is built from is public or ours: the market ledger
d(minv) plus the deterministic town drain, minus the part of our own outflow
that registered in it. Nothing reads the opponent's shed.
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kfarm.rl import spec
from kfarm.rl.net import C_READER, encode_joint
from kfarm.rl.torch_env import TorchVecEnv, NP

WOOL = spec.PRODUCT_LIST.index("WOOL")
MILK = spec.PRODUCT_LIST.index("MILK")
SELL_CH = 8


def mk():
    env = TorchVecEnv(1, device="cpu", obs_mode="v2", market_mode="fast",
                      compile_unit=False, compile_obs=False,
                      compile_step=False, phi_liquid=True)
    env.reset()
    env._observe()
    return env


def pass_actions(env):
    rows = env.rows
    z = lambda k: torch.zeros(rows, k, dtype=torch.long, device=env.device)
    return {"unit_op": torch.full((rows, spec.MAX_UNITS), spec.OP_PASS,
                                  dtype=torch.long, device=env.device),
            "unit_target": z(spec.MAX_UNITS), "unit_qty": z(spec.MAX_UNITS),
            "sell": z(NP), "buy": z(2), "buy_seed": z(5), "buy_animal": z(3),
            "hire": z(1), "land": z(1)}


def test_channel_8_is_no_longer_dead():
    """It was a constant zero on every product and every step."""
    assert C_READER == 9
    env = mk()
    env.step(pass_actions(env))
    env.shed[0, 1, WOOL] = 40                      # the OPPONENT holds wool
    env._pub_prev = env._snap_public()
    a = pass_actions(env)
    a["sell"][1, WOOL] = 12                        # row 1 = seat 1
    env.step(a)
    obs = encode_joint(env)
    rd = obs["readers"]                            # [N, P, NP, C_READER]
    # seat 0 sees them selling wool ...
    assert float(rd[0, 0, WOOL, SELL_CH]) > 0.0
    # ... and nothing on a product nobody touched
    assert abs(float(rd[0, 0, MILK, SELL_CH])) < 1e-6


def test_my_own_sale_is_not_read_as_theirs():
    env = mk()
    env.step(pass_actions(env))
    env.shed[0, 0, WOOL] = 40                      # I hold the wool
    env._pub_prev = env._snap_public()
    a = pass_actions(env)
    a["sell"][0, WOOL] = 12                        # row 0 = seat 0, my sale
    env.step(a)
    assert abs(float(env.opp_sell[0, 0, WOOL])) < 1e-6


def test_it_decays_when_they_stop_selling():
    env = mk()
    env.step(pass_actions(env))
    env.shed[0, 1, WOOL] = 40
    env._pub_prev = env._snap_public()
    a = pass_actions(env)
    a["sell"][1, WOOL] = 12
    env.step(a)
    peak = float(env.opp_sell[0, 0, WOOL])
    assert peak > 0.0
    for _ in range(10):
        env.step(pass_actions(env))
    late = float(env.opp_sell[0, 0, WOOL])
    assert late < 0.5 * peak, (peak, late)         # half-life ~6.6 steps
    assert late > 0.0                              # but it is an average, not a flag


def test_reset_clears_it():
    env = mk()
    env.step(pass_actions(env))
    env.shed[0, 1, WOOL] = 40
    env._pub_prev = env._snap_public()
    a = pass_actions(env)
    a["sell"][1, WOOL] = 12
    env.step(a)
    assert float(env.opp_sell[0, 0, WOOL]) > 0.0
    env.reset()
    assert float(env.opp_sell.abs().max()) == 0.0


def test_migration_leaves_the_network_unchanged():
    """The weight column behind channel 8 never saw gradient, so it still
    holds its random init. Zeroing it makes the new signal inert until
    training moves it, exactly as migrate_obs_v3 did for the padded ones."""
    from kfarm.rl.net import KfarmNet2, ModelConfig
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from migrate_opp_sell import KEY, SELL_COL, migrate_state

    cfg = ModelConfig(arch="v2", board_grid=5, embed_dim=32, depth=1,
                      n_heads=2, mixture_k=2, amount_stats="sampled",
                      aux_margin=False)
    net = KfarmNet2(cfg)
    st = {k: v.clone() for k, v in net.state_dict().items()}
    assert float(st[KEY][:, SELL_COL].abs().max()) > 0.0      # random init
    out = migrate_state(st, "test")
    assert float(out[KEY][:, SELL_COL].abs().max()) == 0.0
    for k, v in out.items():                                  # nothing else moved
        if k != KEY:
            assert torch.equal(v, net.state_dict()[k]), k
    other = torch.equal(out[KEY][:, :SELL_COL],
                        net.state_dict()[KEY][:, :SELL_COL])
    assert other


def test_a_pre_obs_v3_checkpoint_crashes_instead_of_loading_lobotomised():
    """Removing the 1.6k-ladder champion let the zero-padding go with it.
    What must NOT come back is the silent failure it guarded: a mismatched
    stem is DROPPED and re-initialised by load_state_filtered, and the net
    then plays lobotomised (the first v3 arms spent 10 hours "beating" an
    eval reference randomised exactly that way, ref_wr 1.000, money 5k).
    """
    from kfarm.rl.net import (C_READER, C_UNIT2, KfarmNet2, ModelConfig,
                              assert_obs_v3)

    cfg = ModelConfig(arch="v2", board_grid=5, embed_dim=32, depth=1,
                      n_heads=2, mixture_k=2, amount_stats="sampled",
                      aux_margin=False)
    good = {k: v.clone() for k, v in KfarmNet2(cfg).state_dict().items()}
    assert assert_obs_v3(good, "current") is good      # v3 passes untouched

    narrow = {k: v.clone() for k, v in good.items()}
    k = "stem_reader.net.0.weight"
    narrow[k] = narrow[k][:, :C_READER - 2]            # a pre-v3 width
    try:
        assert_obs_v3(narrow, "old")
    except AssertionError as e:
        assert "predates obs v3" in str(e), e
    else:
        raise AssertionError("a pre-v3 reader stem must not load silently")

    noverb = {k2: v for k2, v in good.items() if k2 != "lastverb_emb.weight"}
    try:
        assert_obs_v3(noverb, "old")
    except AssertionError as e:
        assert "lastverb_emb" in str(e), e
    else:
        raise AssertionError("a checkpoint with no lastverb_emb must not load")


def test_bc_builder_episode_reset_clears_the_selling_rate():
    """scripts/build_bc_dataset2.reset_episode_memory is a hand-rolled copy of
    the env's reset guard. On 2026-09-15 it zeroed opp_est and the intent
    buffers but not opp_sell, so each worker's second episode onward opened
    with the previous episode's endgame selling rate (decays in ~30 steps).
    """
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from build_bc_dataset2 import reset_episode_memory

    env = mk()
    env.step(pass_actions(env))
    env.shed[0, 1, WOOL] = 40
    env._pub_prev = env._snap_public()
    a = pass_actions(env)
    a["sell"][1, WOOL] = 12
    env.step(a)
    assert float(env.opp_sell[0, 0, WOOL]) > 0.0
    reset_episode_memory(env)
    assert float(env.opp_sell.abs().max()) == 0.0
    assert float(env.opp_est.abs().max()) == 0.0


def test_opp_sell_feat_false_restores_the_dead_channel():
    """The switch that lets an arm train without the new observation.

    bc5_main and bc5_flat both carry channel 8 and both lose to l99_h64,
    which trained when it was a constant zero (99.4% at u2000 on bc5_main).
    To test whether the channel is the cause, an arm has to be able to turn
    it off -- and turning it off must change NOTHING else, or the comparison
    measures the switch instead of the channel.
    """
    live = mk()
    dead = TorchVecEnv(1, device="cpu", obs_mode="v2", market_mode="fast",
                       compile_unit=False, compile_obs=False,
                       compile_step=False, phi_liquid=True,
                       opp_sell_feat=False)
    dead.reset()
    dead._observe()
    assert live.opp_sell_feat is True and dead.opp_sell_feat is False

    for env in (live, dead):
        env.step(pass_actions(env))
        env.shed[0, 1, WOOL] = 40
        env._pub_prev = env._snap_public()
        a = pass_actions(env)
        a["sell"][1, WOOL] = 12
        env.step(a)

    # the tracker still runs either way -- opp_est depends on the same volume
    assert float(live.opp_sell[0, 0, WOOL]) > 0.0
    assert float(dead.opp_sell[0, 0, WOOL]) > 0.0

    rl = encode_joint(live)["readers"]
    rd = encode_joint(dead)["readers"]
    assert float(rl[..., SELL_CH].abs().max()) > 0.0
    assert float(rd[..., SELL_CH].abs().max()) == 0.0        # constant zero
    # and every other channel is untouched by the switch
    keep = [c for c in range(C_READER) if c != SELL_CH]
    assert torch.equal(rl[..., keep], rd[..., keep])


def test_bc_masking_targets_the_same_column_the_net_reads():
    """--no-opp-sell zeroes the shards' channel 8 and the stem column that
    reads it. Both now come from kfarm.rl.net rather than being redeclared in
    the script, so a change to the reader layout cannot leave one behind."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import bc_train2
    from kfarm.rl.net import OPP_SELL_CH, zero_opp_sell_column

    assert bc_train2.SELL_COL is OPP_SELL_CH is SELL_CH
    assert bc_train2.zero_opp_sell_column is zero_opp_sell_column
    assert SELL_CH < C_READER


def test_one_rule_decides_the_channel_8_column_everywhere():
    """Until 2026-09-18 the same zeroing was open-coded in four places: the
    migrate script, the BC trainer, two h2h launchers, and by hand for the
    eval reference. Any caller that forgot it ran a foreign checkpoint with a
    random column on a live channel. Now one marker on the checkpoint and one
    function decide it, and the constants live in exactly one module.
    """
    import torch

    from kfarm.rl.net import (OPP_SELL_CH, STEM_READER_KEY, KfarmNet2,
                              ModelConfig, align_opp_sell,
                              trained_with_opp_sell, zero_opp_sell_column)

    cfg = ModelConfig(arch="v2", board_grid=5, embed_dim=32, depth=1,
                      n_heads=2, mixture_k=2, amount_stats="sampled",
                      aux_margin=False)
    st = {k: v.clone() for k, v in KfarmNet2(cfg).state_dict().items()}
    assert float(st[STEM_READER_KEY][:, OPP_SELL_CH].abs().max()) > 0.0

    # what the marker means
    assert trained_with_opp_sell({"opp_sell": True}) is True
    assert trained_with_opp_sell({"opp_sell": False}) is False
    assert trained_with_opp_sell({"bc_meta": {"no_opp_sell": True}}) is False
    assert trained_with_opp_sell({"bc_meta": {"no_opp_sell": False}}) is True
    assert trained_with_opp_sell({"model": {}}) is False   # predates the marker

    # an unmarked checkpoint in a channel-feeding env is neutralised
    out = align_opp_sell({"model": st}, st, True, tag="")
    assert float(out[STEM_READER_KEY][:, OPP_SELL_CH].abs().max()) == 0.0
    # every other column untouched
    keep = [c for c in range(st[STEM_READER_KEY].shape[1]) if c != OPP_SELL_CH]
    assert torch.equal(out[STEM_READER_KEY][:, keep],
                       st[STEM_READER_KEY][:, keep])
    for k, v in out.items():
        if k != STEM_READER_KEY:
            assert v is st[k], k                    # no needless copies

    # a marked checkpoint is left alone, and so is any checkpoint in an env
    # that does not feed the channel (the column cannot matter there)
    assert align_opp_sell({"opp_sell": True}, st, True) is st
    assert align_opp_sell({"model": {}}, st, False) is st

    # idempotent, and no-op once already zero
    once = zero_opp_sell_column(st, "")
    assert zero_opp_sell_column(once, "") is once

    # the old script's names still resolve to the same column
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import migrate_opp_sell
    assert migrate_opp_sell.KEY == STEM_READER_KEY
    assert migrate_opp_sell.SELL_COL == OPP_SELL_CH

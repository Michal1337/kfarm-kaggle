"""The recipe must be identical at any world size.

n_envs and minibatch_size are PER RANK, so the same yaml on 2 and 4 ranks
collects different amounts of data per update and averages each gradient over
different numbers of samples. That is the confound between the tile-1.0 arms
D (4 ranks) and r2 (2 ranks). n_envs_total and minibatch_global pin the global
quantities so the rank count becomes a pure throughput choice.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kfarm.rl.config import TrainConfig
from kfarm.rl.ppo import resolve_rank_sizing


def cfg(**ppo):
    c = TrainConfig()
    c.ppo.horizon = 64
    for k, v in ppo.items():
        setattr(c.ppo, k, v)
    return c


def test_globals_give_the_same_recipe_on_every_world_size():
    seen = []
    for world in (1, 2, 4, 8):
        c = cfg(minibatch_global=16384)
        c.env.n_envs_total = 16384
        s = resolve_rank_sizing(c, world)
        seen.append((s["envs_total"], s["mb_global"], s["rows_total"],
                     s["opt_steps_max"]))
        assert s["envs_per_rank"] == 16384 // world
        assert s["mb_per_rank"] == 16384 // world
    assert len(set(seen)) == 1, seen
    # and it reproduces the 2-rank log_nosign run exactly
    assert seen[0] == (16384, 16384, 2 * 16384 * 64, 128)


def test_per_rank_keys_are_untouched_when_no_globals_are_set():
    """Every existing yaml must keep its current meaning."""
    for world in (2, 4):
        c = cfg(minibatch_size=8192)
        c.env.n_envs = 8192
        s = resolve_rank_sizing(c, world)
        assert c.env.n_envs == 8192 and c.ppo.minibatch_size == 8192
        assert s["envs_total"] == 8192 * world        # the old confound, intact
        assert s["mb_global"] == 8192 * world


def test_the_two_knobs_are_independent():
    """Doubling the optimizer batch must not change the data collected."""
    a = cfg(minibatch_global=16384)
    a.env.n_envs_total = 16384
    sa = resolve_rank_sizing(a, 4)
    b = cfg(minibatch_global=32768)
    b.env.n_envs_total = 16384
    sb = resolve_rank_sizing(b, 4)
    assert sa["rows_total"] == sb["rows_total"]
    assert sb["mb_global"] == 2 * sa["mb_global"]
    assert sb["opt_steps_max"] == sa["opt_steps_max"] // 2


def test_indivisible_sizes_fail_loudly():
    """A world size that does not divide the global count must not silently
    round: it would train a different recipe than the yaml asks for."""
    c = cfg(minibatch_global=16384)
    c.env.n_envs_total = 12288                 # 12288 % 5 == 3
    try:
        resolve_rank_sizing(c, 5)
    except AssertionError as e:
        assert "n_envs_total" in str(e), e
    else:
        raise AssertionError("expected an assertion on n_envs_total")

    d = cfg(minibatch_global=20000)            # envs divide by 3, minibatch does not
    d.env.n_envs_total = 12288
    try:
        resolve_rank_sizing(d, 3)
    except AssertionError as e:
        assert "minibatch_global" in str(e), e
    else:
        raise AssertionError("expected an assertion on minibatch_global")


def test_every_hardcoded_reward_mode_is_still_valid():
    """The eval env, the h2h harness and the probe scripts each construct a
    TorchVecEnv with a LITERAL reward_mode, because they only play games and
    read money. Removing the other modes on 2026-09-15 left those literals
    dangling: two from-scratch runs died at their first eval, 11 minutes in,
    on `assert reward_mode in REWARD_MODES` deep inside ppo.evaluate. The
    full test suite was green at the time -- nothing exercised that path.
    """
    import glob
    import re

    from kfarm.rl.torch_env import REWARD_MODES

    root = Path(__file__).resolve().parents[1]
    pat = re.compile(r'reward_mode\s*=\s*"([a-z_]+)"')
    bad = []
    for p in (glob.glob(str(root / "kfarm" / "**" / "*.py"), recursive=True)
              + glob.glob(str(root / "scripts" / "*.py"))):
        for mode in pat.findall(Path(p).read_text(encoding="utf-8")):
            if mode not in REWARD_MODES:
                bad.append((Path(p).name, mode))
    assert not bad, bad


def test_flat_heads_drop_the_hidden_layer_and_nothing_else():
    """head_hidden=False makes every Head a bare Linear off the trunk.

    Every Head in this net is Head(d, d, k), so the hidden layer is a SQUARE
    projection that fuses nothing: 15 x (d^2 + d) params, 247,680 at d=128,
    against 19,995 for all the output layers combined. Turning it off frees
    that budget for the trunk. It changes every head's shape, so it is not
    migratable -- a config using it needs its own BC clone.
    """
    import torch

    from kfarm.rl.net import Head, KfarmNet2, ModelConfig

    def mk(d, mlp=4.0, hh=True):
        return ModelConfig(arch="v2", board_grid=5, embed_dim=d, depth=4,
                           n_heads=8, mlp_ratio=mlp, mixture_k=4,
                           amount_stats="sampled", aux_margin=False,
                           head_hidden=hh)

    # the flag reaches the Heads
    deep = KfarmNet2(mk(128))
    flat = KfarmNet2(mk(128, hh=False))
    heads_deep = [m for m in deep.modules() if isinstance(m, Head)]
    heads_flat = [m for m in flat.modules() if isinstance(m, Head)]
    assert len(heads_deep) == len(heads_flat) > 0
    assert all(h.hidden and hasattr(h, "up") for h in heads_deep)
    assert all((not h.hidden) and not hasattr(h, "up") for h in heads_flat)

    # a flat head is exactly its output layer, and still runs
    x = torch.randn(3, 128)
    h = Head(128, 128, 7, hidden=False)
    assert torch.allclose(h(x), h.out(x))
    assert h(x).shape == (3, 7)

    # the saving is the `up` layers, nothing else
    saved = sum(p.numel() for p in deep.parameters()) - \
        sum(p.numel() for p in flat.parameters())
    ups = sum(p.numel() for h in heads_deep for p in h.up.parameters())
    assert saved == ups, (saved, ups)

    # default is unchanged: existing configs keep the hidden layer
    assert ModelConfig().head_hidden is True

    # the width chosen for the ablation matches the baseline parameter count
    base = sum(p.numel() for p in KfarmNet2(mk(128)).parameters())
    alt = sum(p.numel() for p in KfarmNet2(mk(152, mlp=2.0, hh=False)).parameters())
    assert abs(alt - base) / base < 0.005, (base, alt)


def test_a_reference_of_another_architecture_loads_at_its_own_shape():
    """The eval reference is a frozen OPPONENT, not a copy of the training
    model, so a 152-dim arm must still be able to measure itself against the
    128-dim yardstick. Until 2026-09-17 the trainer built it from cfg.model,
    which kept 15 tensors of 182 and turned the reference into noise.
    """
    import torch

    from kfarm.rl.net import KfarmNet2, ModelConfig, infer_model_cfg
    from kfarm.rl.ppo import load_state_filtered

    def mk(d, mlp=4.0, hh=True, L=4):
        return ModelConfig(arch="v2", board_grid=5, embed_dim=d, depth=L,
                           n_heads=8, mlp_ratio=mlp, mixture_k=4,
                           amount_stats="sampled", aux_margin=False,
                           head_hidden=hh)

    ref_state = KfarmNet2(mk(128)).state_dict()
    training_cfg = mk(152, mlp=2.0, hh=False)          # the flat arm

    got = infer_model_cfg(ref_state, training_cfg)
    assert (got.embed_dim, got.depth, got.mlp_ratio, got.head_hidden) == \
        (128, 4, 4.0, True), got
    assert got.n_heads == training_cfg.n_heads          # not recoverable, inherited

    # and it now loads STRICTLY, no re-initialised tensors
    load_state_filtered(KfarmNet2(got), ref_state, tag="eval_ref", strict=True)

    # a same-arch reference is unchanged by the inference
    same = infer_model_cfg(KfarmNet2(mk(152, mlp=2.0, hh=False)).state_dict(),
                           training_cfg)
    assert (same.embed_dim, same.mlp_ratio, same.head_hidden) == (152, 2.0, False)

    # depth is read from the block count, not assumed
    deep = infer_model_cfg(KfarmNet2(mk(384, L=6)).state_dict(), training_cfg)
    assert (deep.embed_dim, deep.depth) == (384, 6), deep


def test_no_undefined_names_in_the_trainer_or_scripts():
    """Two runs died 13 minutes in at their first eval on `cfg.env` inside a
    method that only has `self.cfg` (2026-09-18). 105 tests passed because
    none of them drives a trainer to an eval. A static undefined-name scan
    catches that whole class in a second, so it runs with the suite.
    """
    import subprocess
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    files = [str(p) for p in (root / "kfarm").rglob("*.py")]
    files += [str(p) for p in (root / "scripts").glob("*.py")]
    r = subprocess.run([sys.executable, "-m", "pyflakes", *files],
                       capture_output=True, text=True)
    bad = [ln for ln in r.stdout.splitlines()
           if "undefined name" in ln
           # a `del` at the end of a loop makes pyflakes see the closures
           # above it as unbound; the script runs (arch_speed benchmark)
           and "arch_speed.py" not in ln]
    assert not bad, "\n".join(bad)


def test_the_architecture_travels_inside_the_checkpoint():
    """n_heads is NOT recoverable from tensor shapes (qkv is [3d, d] for any
    head count), and inferring it from the RUN's config ran the 8-head
    reference as a 4-head net inside both bc6 arms (2026-09-18): same
    tensors, regrouped, a different function, and a ref_wr of 0.937 for a
    clone 50 updates old. Now every checkpoint carries model_cfg and the
    loader uses it first; the shape inference is the last resort and warns.
    """
    from kfarm.rl.net import (KfarmNet2, ModelConfig, model_cfg_of,
                              model_cfg_record)

    def mk(d, heads, depth=4, mlp=4.0, hh=True):
        return ModelConfig(arch="v2", board_grid=5, embed_dim=d, depth=depth,
                           n_heads=heads, mlp_ratio=mlp, mixture_k=4,
                           amount_stats="sampled", aux_margin=False,
                           head_hidden=hh)

    ref_cfg = mk(128, 8)                          # the reference: 8 heads
    run_cfg = mk(160, 4, mlp=2.0, hh=False)       # a bc6 arm: 4 heads
    st = KfarmNet2(ref_cfg).state_dict()

    # 1. with the record, exact -- including n_heads
    ck = {"model": st, "model_cfg": model_cfg_record(ref_cfg)}
    got = model_cfg_of(ck, st, run_cfg, tag="t")
    assert got == ref_cfg

    # 2. without it, and no config.yaml beside it, shapes are used and
    #    n_heads is inherited from the run -- the failure this test exists for
    got = model_cfg_of({"model": st}, st, run_cfg, tag="t")
    assert (got.embed_dim, got.depth, got.mlp_ratio, got.head_hidden) == \
        (128, 4, 4.0, True)
    assert got.n_heads == 4                        # WRONG for this ref, by design visible
    assert got != ref_cfg

    # 3. the record round-trips through what the trainer saves
    rec = model_cfg_record(run_cfg)
    assert ModelConfig(**rec) == run_cfg


def test_gradient_accumulation_matches_a_single_backward():
    """grad_accum is a MEMORY lever: chunking a minibatch's forward/backward
    must leave the gradient, and therefore the step, unchanged. The 11M at
    batch 65536 wants 108 GB per rank, more than a 70 GB MIG slice or an
    80 GB H100, so the alternative to this is shrinking the batch, which is
    a different recipe.
    """
    import torch

    torch.manual_seed(0)
    net = torch.nn.Sequential(torch.nn.Linear(16, 32), torch.nn.GELU(),
                              torch.nn.Linear(32, 4))
    x = torch.randn(64, 16)
    y = torch.randn(64, 4)

    def grads_single():
        net.zero_grad(set_to_none=True)
        ((net(x) - y) ** 2).mean().backward()
        return [p.grad.clone() for p in net.parameters()]

    def grads_chunked(k):
        net.zero_grad(set_to_none=True)
        c = (x.shape[0] + k - 1) // k
        parts = [(x[i:i + c], y[i:i + c]) for i in range(0, x.shape[0], c)]
        for xb, yb in parts:
            (((net(xb) - yb) ** 2).mean() / len(parts)).backward()
        return [p.grad.clone() for p in net.parameters()]

    one = grads_single()
    for k in (2, 4, 8):
        for a, b in zip(one, grads_chunked(k)):
            assert torch.allclose(a, b, atol=1e-6), (k, (a - b).abs().max())

"""KfarmNet2 — the OWL-ladder architecture, consolidated.

Was three modules. `model.py` and `joint.py` each carried one dead network
alongside the machinery this one actually needs, so the split cost two extra
files and an import cycle for no benefit:

  model.py  -> KfarmNet     (v1, flat factored heads)   DELETED
  joint.py  -> KfarmJointNet (one forward per game)     DELETED
  net2.py   -> KfarmNet2                                kept, below

Nothing we hold is v1 or joint: every checkpoint in runs/, every clone, and
every archived submission loads as net2. The shared pieces both files really
provided -- the transformer blocks and heads (from model), the joint token
layout, attention mask and encoder (from joint) -- are inlined here in that
order, since KfarmNet2 is built out of both.

Layout: config + blocks + heads (was model.py), then the joint token layout
and encoder (was joint.py), then KfarmNet2 itself (was net2.py).
"""

import math
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from torch import nn

from . import spec
from .torch_env import G, P, U, NI, NP, NC, NA, WHEAT, FERT
from .torch_obs import tile_features, compute_masks_t, _money_feat, _log_feat


NEG_INF = float("-inf")


@dataclass
class ModelConfig:
    arch: str = "v2"                     # only "v2" (KfarmNet2) exists; v1 and joint were removed
    embed_dim: int = 128
    depth: int = 4
    n_heads: int = 8
    mlp_ratio: float = 4.0
    # False: heads read the trunk directly (bare Linear), no per-head
    # hidden layer. See Head. Changes every head shape, so a checkpoint
    # cannot migrate across it -- needs its own BC clone.
    head_hidden: bool = True
    # joint arch: board tokens per farm side = grid^2. 10 = one token per tile
    # (no conv), 5/3 = conv stem with stride-2 stages (3x3 kernels mix across
    # patch boundaries before tokenization). Board tokens are pure attention
    # context — no head reads them directly — so this trades spatial
    # addressability for ~2.2x (grid 5) trunk FLOPs.
    # 5 = 2x2 conv-pooled board tokens. NOTE: this is NOT lossy compression
    # in the information sense — 4 tiles x 27 channels = 108 numbers enter a
    # 128-dim token through a 3x3 conv, so per-tile state is recoverable in
    # principle. The real GOTO weakness is on the OUTPUT side: head_unit_target
    # emits 100 tile logits from ONE pooled vector, which is equally true at
    # grid 10. Fixing that needs a POINTER head scoring tile tokens directly
    # (OWL's target-entity design); grid 10 is a prerequisite for that, not a
    # fix on its own, and costs ~5x attention (T 123 -> 273).
    board_grid: int = 5
    sell_mixture_k: int = 3              # mixture components for ALL count heads
    mixture_k: int = 8                   # v2 arch: components for its count heads (OWL: 8)
    # v2 amount-head statistics at update time: "exact" = full grid
    # enumeration (mix_grid2) for entropy/teacher-KL; "sampled" = closed-form
    # logp + stratified-quantile estimates (OWL entropy_ship_quantiles
    # pattern) — no grids in the training path at all.
    amount_stats: str = "exact"
    sell_log_scale_min: float = -3.0     # exp(-3) ~ 0.05 units: near-deterministic
    sell_log_scale_max: float = 3.5      # exp(3.5) ~ 33 units: broad exploration
    aux_margin: bool = True
    init_frugal: bool = False            # narrow buy-head init + mild land tilt
    init_mode: str = "anchored"          # anchored (evenly spread) | budget (zero-heavy buy heads + land tilt)
    init_chain_bias: float = 0.0         # >0: prior on the animal pipeline ops (pickup/place/feed/care/build); 0 = off
    critic_mode: str = "linear"          # linear (2-out head) | softmax (winner prob, zero-sum) | independent (per-player sigmoid, non-zero-sum)

    def validate(self):
        assert self.arch in ("v1", "joint", "v2")
        assert self.amount_stats in ("exact", "sampled")
        assert self.embed_dim % self.n_heads == 0
        assert self.board_grid in (10, 5, 3)
        assert self.critic_mode in ("linear", "softmax", "independent")


def _orthogonal_(module, gain=1.0):
    for m in module.modules():
        if isinstance(m, (nn.Linear, nn.Conv2d)):
            nn.init.orthogonal_(m.weight, gain=gain)
            if m.bias is not None:
                nn.init.zeros_(m.bias)


class Stem(nn.Module):
    def __init__(self, c_in, d):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(c_in, d), nn.GELU(), nn.Linear(d, d))

    def forward(self, x):
        return self.net(x)


class SelfAttention(nn.Module):
    """Explicit QKV + F.scaled_dot_product_attention.

    nn.MultiheadAttention routes through `_native_multi_head_attention`, which
    materializes the full [B,H,T,T] score matrix (23.9 GiB at minibatch 16384)
    — it never picks the flash/mem-efficient kernels. This module always goes
    through SDPA, which does.
    """

    def __init__(self, d, n_heads):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d // n_heads
        self.qkv = nn.Linear(d, 3 * d)
        self.out_proj = nn.Linear(d, d)

    def forward(self, x, attn_mask=None):
        B, T, d = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        shp = (B, T, self.n_heads, self.head_dim)
        q = q.view(shp).transpose(1, 2)
        k = k.view(shp).transpose(1, 2)
        v = v.view(shp).transpose(1, 2)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        return self.out_proj(a.transpose(1, 2).reshape(B, T, d))


class Block(nn.Module):
    def __init__(self, d, n_heads, mlp_ratio, depth):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.attn = SelfAttention(d, n_heads)
        self.ln2 = nn.LayerNorm(d)
        hidden = int(d * mlp_ratio)
        self.ff = nn.Sequential(nn.Linear(d, hidden), nn.GELU(), nn.Linear(hidden, d))

    def forward(self, x, attn_mask=None):
        h = self.ln1(x)
        x = x + self.attn(h, attn_mask=attn_mask)
        x = x + self.ff(self.ln2(x))
        return x


class Head(nn.Module):
    """concat(inputs) -> Linear -> GELU -> Linear(out), or straight to out.

    With head_hidden=False the hidden layer is dropped and the head is a bare
    Linear(d_in, d_out) off the trunk. Every Head in this net is built as
    Head(d, d, k), so `up` is a SQUARE projection that fuses nothing -- it
    buys one nonlinearity per head and costs 15 x (d^2 + d). At d=128 that
    is 247,680 params against 19,995 for all the output layers combined.
    Dropping it lets the same budget go into the trunk instead.
    """

    def __init__(self, d_in, d, d_out, hidden=True):
        super().__init__()
        self.hidden = bool(hidden)
        if self.hidden:
            self.up = nn.Linear(d_in, d)
            self.out = nn.Linear(d, d_out)
        else:
            self.out = nn.Linear(d_in, d_out)

    def forward(self, x):
        if not self.hidden:
            return self.out(x)
        return self.out(F.gelu(self.up(x)))


# --------------------------------------------------------------------------
# Distributions
# --------------------------------------------------------------------------


def masked_categorical(logits, mask):
    """logits [..., K], mask [..., K] bool. Returns log-probs with illegal -inf."""
    logits = logits.masked_fill(~mask, -1e9)
    return F.log_softmax(logits, dim=-1)


def categorical_sample(logp, deterministic):
    """Gumbel-max sampling: argmax(logp + Gumbel) is exactly a categorical
    draw, but is a single fused elementwise+reduce instead of multinomial's
    normalize/sort/search (measurably cheaper at our 6-heads-per-forward
    rate, and it keeps arbitrary batch shapes without reshaping)."""
    if deterministic:
        return logp.argmax(dim=-1)
    # exponential-race form of Gumbel-max: argmax(logp - log(E)), E~Exp(1).
    # (equivalent to argmax(logp + Gumbel) and avoids the nested-log
    # precedence trap, with no clamping needed - exponential_() is > 0)
    e = torch.empty_like(logp).exponential_()
    return (logp - e.log()).argmax(dim=-1)


def floor_mix(logp, mask, eps):
    """An exploration floor on a masked categorical: mix eps of the uniform
    distribution over the LEGAL options into it,
        p' = (1 - eps) * p + eps * uniform(legal),
    so every legal option keeps probability >= eps / n_legal however far the
    policy pushes it down. Applied identically at collect and at update, so
    the PPO ratio stays exact. The same amount goes to every legal option,
    so the argmax (deterministic play: eval, h2h, deploy) is unchanged.
    eps 0 returns the input untouched."""
    if eps <= 0.0:
        return logp
    p = logp.float().exp() * mask.float()
    p = p / p.sum(-1, keepdim=True).clamp_min(1e-38)      # no-op on masked input
    u = mask.float() / mask.sum(-1, keepdim=True).clamp(min=1).float()
    mixed = (1.0 - eps) * p + eps * u
    return torch.where(mask, mixed.clamp_min(1e-38).log(),
                       torch.full_like(mixed, -1e9))


def categorical_entropy(logp):
    p = logp.exp()
    return -(p * logp.clamp_min(-1e9)).sum(-1)


def init_mixture_bias_(head, k, n_groups=1, scale_bias=None):
    """Fix the zero-init pathology of mixture heads: zeroed params put a
    NARROW peak at upper/2 (sigmoid(0)*upper, mid log-scale) — at init the
    policy would buy ~half the maximum of everything every turn.

    Default (scale_bias None) is OWL-anchored: component means evenly
    spaced across the range (raw mean = logit((2i+1)/2k), i.e. fractions
    1/6, 1/2, 5/6 of upper for k=3) with MODERATE scales (raw 0.8 ->
    ~4.4 units, std ~8). Coverage comes from the spread anchors, not fat
    tails — the old broad init (raw scale 6.0 -> scale ~33) put ~18% of
    every component's mass on the boundary cell, so init policies opened
    with max-quantity purchases; anchored init keeps that below ~1%.
    Means are fractions of `upper`, so sell's state-truncated bound
    rescales the anchors automatically.

    scale_bias set = legacy mode (means ~2% of upper): 6.0 -> broad
    max-entropy tails, negative -> narrow ("frugal" timid spender).
    Param layout per group: (mix logits k | raw means k | raw log-scales k)."""
    with torch.no_grad():
        b = head.out.bias.view(n_groups, 3 * k)
        if scale_bias is None:
            fr = (2.0 * torch.arange(k, dtype=torch.float32) + 1.0) / (2.0 * k)
            b[:, k:2 * k] = torch.log(fr / (1.0 - fr))
            b[:, 2 * k:] = 0.8
        else:
            b[:, k:2 * k] = -4.0    # sigmoid -> mean ~= 2% of upper
            b[:, 2 * k:] = scale_bias


def init_mixture_budget_(head, k, n_groups=1, zero_w=2.0):
    """Budget-aware mixture init for heads whose actions COST money: the
    component WEIGHTS carry frugality, not truncated means. Component 0 is
    anchored at ~0 quantity (narrow) with heavy weight, later components at
    geometrically growing fractions of the range with geometrically falling
    weight — expected outlay per head stays small while the full range keeps
    real (if rare) probability mass, so there is no exploration cliff.
    zero_w tunes stinginess: mix logits run linspace(+zero_w, -zero_w);
    at zero_w=2, k=3 the weights are (0.87, 0.12, 0.016).
    Param layout per group: (mix logits k | raw means k | raw log-scales k)."""
    with torch.no_grad():
        b = head.out.bias.view(n_groups, 3 * k)
        b[:, :k] = torch.linspace(zero_w, -zero_w, k)
        fr = torch.logspace(math.log10(0.005), math.log10(0.3), k)
        b[:, k:2 * k] = torch.log(fr / (1.0 - fr))
        b[:, 2 * k:] = torch.linspace(-1.5, 0.8, k)


def _mixture_params(params, upper, k, log_scale_min, log_scale_max):
    """params [..., 3k] -> (mix_logits, mean in [0, upper], scale, inv_scale).

    ALWAYS fp32: sigma(hi)-sigma(lo) in the tails is a catastrophic
    cancellation, and bf16 (3 significant digits) underflows it differently
    per kernel fusion — collect logp and update logp then disagree by tens
    of nats on tail samples (measured: kl spikes to 2e4 eager, 5e14 under
    compile). fp32 everywhere makes the two paths agree; the tensors are
    tiny, the cost is nil.
    """
    mix_logits, raw_mean, raw_scale = params.float().split(k, dim=-1)
    upper_f = upper.to(torch.float32).clamp(min=0).unsqueeze(-1)         # [..., 1]
    mean = torch.sigmoid(raw_mean) * upper_f                              # [..., k]
    log_scale = log_scale_min + torch.sigmoid(raw_scale) * (log_scale_max - log_scale_min)
    return mix_logits, mean, torch.exp(log_scale), torch.exp(-log_scale)


def logistic_mixture_grid_logp(params, upper, k, log_scale_min, log_scale_max,
                               grid_max=None):
    """Exact log-probs of a boundary-collapsed discretized logistic mixture.

    Cell n covers [n-.5, n+.5); cell 0 additionally absorbs the lower tail and
    cell `upper` the upper tail, so the support 0..upper carries exactly all
    mass — the SAME distribution `logistic_mixture_sample` draws from (round +
    clamp), and the same clamp semantics the engine applies to counts.
    UPDATE-TIME ONLY (entropy/KL need the grid); collect samples analytically.
    Returns log-probs [..., grid_max+1]; counts > upper are -inf.
    """
    G = (grid_max if grid_max is not None else spec.SELL_MAX) + 1
    mix_logits, mean, _, inv_scale = _mixture_params(
        params, upper, k, log_scale_min, log_scale_max)
    grid = torch.arange(G, device=params.device, dtype=torch.float32)
    gview = grid.view(*([1] * (params.dim() - 1)), 1, -1)
    z_hi = (gview + 0.5 - mean.unsqueeze(-1)) * inv_scale.unsqueeze(-1)
    z_lo = (gview - 0.5 - mean.unsqueeze(-1)) * inv_scale.unsqueeze(-1)
    cdf_hi = torch.sigmoid(z_hi)                                          # [..., k, G]
    cdf_lo = torch.sigmoid(z_lo)
    # boundary collapse: cell 0 absorbs the lower tail, cell `upper` the upper
    # (torch.where, not in-place writes: sigmoid outputs are autograd-tracked)
    grid_idx = torch.arange(G, device=params.device)
    cdf_lo = torch.where(grid_idx.view(*([1] * (cdf_lo.dim() - 1)), -1) == 0,
                         torch.zeros_like(cdf_lo), cdf_lo)
    at_upper = (grid_idx.view(*([1] * upper.dim()), -1) == upper.unsqueeze(-1))
    cdf_hi = torch.where(at_upper.unsqueeze(-2), torch.ones_like(cdf_hi), cdf_hi)
    prob = (cdf_hi - cdf_lo).clamp_min(1e-8)
    mix_logp = F.log_softmax(mix_logits, dim=-1).unsqueeze(-1)            # [..., k, 1]
    grid_logp = torch.logsumexp(mix_logp + prob.log(), dim=-2)            # [..., G]
    legal = grid_idx.view(*([1] * upper.dim()), -1) <= upper.unsqueeze(-1)
    grid_logp = grid_logp.masked_fill(~legal, -1e9)
    return F.log_softmax(grid_logp, dim=-1)     # exact normalization (drift ~eps)


def logistic_mixture_sample(params, upper, k, log_scale_min, log_scale_max,
                            deterministic=False):
    """O(k) analytic draw from the boundary-collapsed discretized mixture.

    Component via Gumbel-max, logistic inverse-CDF, round, clamp to [0, upper]
    — exactly the distribution logistic_mixture_grid_logp scores. NO grid
    enumeration: this is the collect-path fast path.
    deterministic: mean of the highest-weight component (approximate mode).
    """
    mix_logits, mean, scale, _ = _mixture_params(
        params, upper, k, log_scale_min, log_scale_max)
    if deterministic:
        comp = mix_logits.argmax(dim=-1, keepdim=True)
        x = mean.gather(-1, comp).squeeze(-1)
    else:
        e = torch.empty_like(mix_logits).exponential_()
        comp = (mix_logits - e.log()).argmax(dim=-1, keepdim=True)
        mean_c = mean.gather(-1, comp).squeeze(-1)
        scale_c = scale.gather(-1, comp).squeeze(-1)
        u = torch.rand_like(mean_c).clamp(1e-6, 1.0 - 1e-6)
        x = mean_c + scale_c * (u.log() - (-u).log1p())
    return torch.minimum(x.round().long().clamp(min=0), upper.long().clamp(min=0))


def logistic_mixture_logp_at(params, n, upper, k, log_scale_min, log_scale_max):
    """Closed-form logp of counts n under the boundary-collapsed mixture, O(k).

    Must agree with logistic_mixture_grid_logp gathered at n (consistency
    test-enforced); used by act() so collect never touches the grid.
    """
    mix_logits, mean, _, inv_scale = _mixture_params(
        params, upper, k, log_scale_min, log_scale_max)
    nf = n.to(torch.float32).unsqueeze(-1)                                # [..., 1]
    z_hi = (nf + 0.5 - mean) * inv_scale
    z_lo = (nf - 0.5 - mean) * inv_scale
    at_hi = (n >= upper).unsqueeze(-1)
    at_lo = (n <= 0).unsqueeze(-1)
    cdf_hi = torch.where(at_hi, torch.ones_like(z_hi), torch.sigmoid(z_hi))
    cdf_lo = torch.where(at_lo, torch.zeros_like(z_lo), torch.sigmoid(z_lo))
    prob = (cdf_hi - cdf_lo).clamp_min(1e-8)
    return torch.logsumexp(F.log_softmax(mix_logits, dim=-1) + prob.log(), dim=-1)


MIX_HEADS = ("unit_qty", "sell", "buy", "buy_seed", "buy_animal")
CAT_HEADS = ("unit_op", "unit_target", "hire", "land")


def mix_uppers(masks, rows, device):
    """Per-head truncation bounds. Only sell is state-truncated; the rest use
    the full structural grid (engine clamps; same-turn revenue may fund)."""
    full = lambda n, v: torch.full((rows, n), v, dtype=torch.long, device=device)
    return {
        "unit_qty": full(spec.MAX_UNITS, spec.QTY_MAX),
        "sell": masks["sell_upper"].long(),
        "buy": full(len(spec.BUYABLE), spec.QTY_MAX),
        "buy_seed": full(len(spec.CROP_LIST), spec.SEED_MAX),
        "buy_animal": full(len(spec.ANIMAL_LIST), spec.QTY_MAX),
    }


def _grid_max(head):
    return spec.SEED_MAX if head == "buy_seed" else spec.SELL_MAX


def mix_grids(mixp, uppers, cfg):
    """Raw mixture params -> full count-grid log-probs (update path only)."""
    return {h: logistic_mixture_grid_logp(
                mixp[h], uppers[h], cfg.sell_mixture_k,
                cfg.sell_log_scale_min, cfg.sell_log_scale_max,
                grid_max=_grid_max(h))
            for h in MIX_HEADS}


TOKEN_TYPES = 7  # tiles_self, tiles_opp, product, unit, global, plan, value
_BUY_PRODUCT_IDX = [spec.PRODUCT_LIST.index(p) for p in spec.BUYABLE]


@dataclass
class PolicyOutput:
    actions: dict
    logp: torch.Tensor            # [B] joint log-prob of used heads
    entropy: torch.Tensor         # [B] summed entropy of used heads
    value: torch.Tensor           # [B]
    aux_margin: torch.Tensor      # [B]
    used: dict = field(default_factory=dict)
    head_logp: dict = field(default_factory=dict)   # per-head log-prob grids (teacher KL)




def teacher_kl(teacher_logp, student_logp, used):
    """Sum over used head entries of KL(teacher || student), per batch row."""
    total = 0.0
    for head in ("unit_op", "unit_target", "unit_qty", "sell", "buy", "buy_seed",
                 "buy_animal", "hire", "land"):
        t = teacher_logp[head]
        s = student_logp[head]
        u = used[head].to(t.dtype)
        p = t.exp()
        kl = (p * (t.clamp_min(-1e9) - s.clamp_min(-1e9))).sum(-1)
        if kl.dim() == 2:
            total = total + (kl * u).sum(-1)
        else:
            total = total + kl * u.squeeze(-1)
    return total


# Feature widths. Keep these EQUAL to the number of channels actually written
# in encode_joint(): trailing all-zero channels are dead weight in every stem
# matmul and hide layout drift. Layouts are listed at their fill sites.
C_PRODJ = 7                          # public product features (0..6)
C_READER = 9                         # private per-product reader (0..6)
                                     # + 7: est. OPPONENT holdings (obs v3)
                                     # + 8: their SELLING RATE (obs v3.1)
# obs v3 unit channels appended after spec.C_UNIT: last-intent memory
# (gate, dx, dy, dist, streak) -- see encode_joint fill site
C_UNIT2 = spec.C_UNIT + 5


OPP_SELL_CH = 8                                  # reader channel: their sell rate
STEM_READER_KEY = "stem_reader.net.0.weight"     # the layer that reads it


def trained_with_opp_sell(ck):
    """Did the model in this checkpoint train with reader channel 8 FED?

    Checkpoints written before 2026-09-15 saw a constant zero there, so the
    weight column behind it never received gradient and still holds its random
    init. Anything written since carries the marker, so "no marker" means "no
    channel" and is the safe default.
    """
    if isinstance(ck, dict):
        if "opp_sell" in ck:
            return bool(ck["opp_sell"])
        bc = ck.get("bc_meta")
        if isinstance(bc, dict) and "no_opp_sell" in bc:
            return not bool(bc["no_opp_sell"])
    return False


def zero_opp_sell_column(state, tag=""):
    """Make reader channel 8 inert: zero the one stem column that reads it.

    Equivalent to feeding the model zeros on that channel, and idempotent.
    """
    w = state.get(STEM_READER_KEY)
    if w is None:
        return state
    if w.shape[1] <= OPP_SELL_CH:
        raise AssertionError(
            "%s: %s has %d input columns, too few for channel %d"
            % (tag or "checkpoint", STEM_READER_KEY, w.shape[1], OPP_SELL_CH))
    before = float(w[:, OPP_SELL_CH].abs().max())
    if before == 0.0:
        return state
    w = w.clone()
    w[:, OPP_SELL_CH] = 0.0
    out = dict(state)
    out[STEM_READER_KEY] = w
    if tag:
        print("%s: neutralised reader channel %d (max |w| was %.4g)"
              % (tag, OPP_SELL_CH, before), flush=True)
    return out


def align_opp_sell(ck, state, env_feeds_channel, tag=""):
    """One rule, applied everywhere a FOREIGN net is loaded to play.

    A net that never trained with channel 8 has random weights on it. Run it
    in an env that feeds the channel and those weights inject noise into a
    policy that has no idea what the signal means -- which is how l99_h64
    came to play handicapped in every h2h between 09-15 and 09-17, and why
    the eval reference had to be migrated by hand beforehand.

    Applied by the trainer (eval reference, opponent pool, teacher, resume)
    and by scripts/roundrobin.py, so no caller has to remember.
    """
    if env_feeds_channel and not trained_with_opp_sell(ck):
        return zero_opp_sell_column(state, tag)
    return state


def model_cfg_from_yaml(path):
    """Just the model: section of a run config, as a ModelConfig.

    Old run configs carry env/ppo keys that no longer exist (win_tiebreak,
    the deleted reward modes); TrainConfig.from_yaml refuses them, and that
    refusal is what sent roundrobin down its silent fallback. The
    architecture section is all a loader needs, and unknown keys inside it
    are dropped rather than fatal.
    """
    import dataclasses

    import yaml

    with open(path) as f:
        raw = yaml.safe_load(f) or {}
    m = raw.get("model") or {}
    known = {f.name for f in dataclasses.fields(ModelConfig)}
    return ModelConfig(**{k: v for k, v in m.items() if k in known})


def model_cfg_of(ck, state, base, path=None, tag=""):
    """The architecture to build for a checkpoint that is about to PLAY.

    Three sources, in order of trust:
      1. ck["model_cfg"]: written by the trainer and the BC trainer since
         2026-09-18. Exact, including n_heads.
      2. runs/<run>/config.yaml next to the file: exact, if it is there.
      3. the tensor shapes, via infer_model_cfg: exact for width, depth,
         mlp_ratio and head layout, but n_heads is NOT in the shapes and is
         inherited from `base`. That inheritance silently ran the 8-head
         reference as a 4-head net inside both bc6 arms (2026-09-18), so it
         is a last resort and says so.
    """
    if isinstance(ck, dict) and isinstance(ck.get("model_cfg"), dict):
        return ModelConfig(**ck["model_cfg"])
    if path is not None:
        from pathlib import Path
        own = Path(path).parent / "config.yaml"
        if own.exists():
            try:
                return model_cfg_from_yaml(str(own))
            except Exception as e:                       # noqa: BLE001
                print("%s: could not read %s (%s); inferring from shapes"
                      % (tag or path, own, e), flush=True)
    got = infer_model_cfg(state, base)
    print("%s: architecture inferred from tensor shapes; n_heads=%d ASSUMED "
          "from this run's config (not recoverable from shapes). Add "
          "model_cfg to the checkpoint to make this exact."
          % (tag or "checkpoint", got.n_heads), flush=True)
    return got


def model_cfg_record(mc):
    """What to stamp into a checkpoint so model_cfg_of never has to guess."""
    import dataclasses
    return dataclasses.asdict(mc)


def infer_model_cfg(state, base):
    """The architecture a checkpoint was trained with, read off its tensors.

    The EVAL REFERENCE and the OPPONENT POOL are frozen opponents, not copies
    of the training model, so there is no reason they must share its shape --
    but the trainer used to build them from cfg.model, which silently
    lobotomised any reference of a different size (2026-09-17: a 152-dim arm
    loaded the 128-dim reference and kept 15 tensors of 182).

    Recoverable from shapes: embed_dim and mlp_ratio from block 0, depth from
    the block count, head_hidden from whether the heads have an `up` layer.
    NOT recoverable: n_heads, which changes only a reshape, so it is taken
    from `base` -- fine while every model here uses 8, and a mismatch there
    would change behaviour without changing shapes.
    """
    import dataclasses

    qkv = state.get("blocks.0.attn.qkv.weight")
    ff = state.get("blocks.0.ff.0.weight")
    if qkv is None or ff is None:
        return base
    d = int(qkv.shape[1])
    depth = 1 + max(int(k.split(".")[1]) for k in state
                    if k.startswith("blocks.") and k.split(".")[1].isdigit())
    out = dataclasses.replace(
        base, embed_dim=d, depth=depth,
        mlp_ratio=float(ff.shape[0]) / d,
        head_hidden=any(k.endswith(".up.weight") and k.startswith("head_")
                        for k in state))
    if d % base.n_heads:
        raise SystemExit(
            "inferred embed_dim %d is not divisible by n_heads %d" % (d, base.n_heads))
    return out


def assert_obs_v3(st, tag="checkpoint"):
    """Fail loudly if a state dict predates obs v3.

    Until 2026-09-16 this zero-padded old checkpoints instead. That was
    needed while the 1.6k-ladder champion was still in the loop; it is
    gone now and every surviving checkpoint is v3 or later. The padding
    is worth deleting rather than keeping, because the failure it guarded
    against is silent: load_state_filtered DROPS a mismatched stem and
    re-initialises it, and the first v3 arms spent 10 hours "beating" an
    eval reference that had been randomised exactly that way (ref_wr
    1.000, reference money 5k). An assert turns that into a startup crash.
    """
    for key, want in (("stem_unit.net.0.weight", C_UNIT2),
                      ("stem_reader.net.0.weight", C_READER)):
        w = st.get(key)
        if w is not None and w.shape[1] != want:
            raise AssertionError(
                "%s: %s has %d input columns, expected %d -- this predates "
                "obs v3 and loading it would silently re-initialise the stem"
                % (tag, key, w.shape[1], want))
    if "lastverb_emb.weight" not in st and "stem_unit.net.0.weight" in st:
        raise AssertionError(
            "%s: no lastverb_emb -- predates obs v3" % tag)
    return st


C_SHED = NI + 3                      # 12 per-item counts + total + free + any-animal
N_GPUB_SCALAR = 18                   # global scalars (0..17)
C_GPUB = N_GPUB_SCALAR + len(spec.SHOP_LIST)   # + one count per shop type

N_TILE = 2 * G                       # 200 (obs stays per-tile; board TOKEN
                                     # count is set by cfg.board_grid)
# max town absorption for one product: MAX_SHOP_INSTANCES single-product shops
# (2x rate) x 6 ticks/day + the town centre's 1/day
MAX_TOWN_DEMAND = 8 * 12.0 + 1.0     # 97
PLAYER_BLOCK = U + NP + 2            # units + readers + shed + plan


def token_layout(board_grid, n_value=1):
    """Sequence layout for grid x grid board tokens per farm.

    Returns (n_board, idx_gpub, idx_p, idx_v, t_total); products occupy
    [n_board, n_board+NP), gpub is idx_gpub, player blocks start at idx_p.
    n_value: 1 (linear critic, classic) or 2 (softmax winner critic — one
    value token per player, OWL critic_value_tokens pattern).
    """
    n_board = 2 * board_grid * board_grid
    idx_gpub = n_board + NP
    idx_p = (idx_gpub + 1, idx_gpub + 1 + PLAYER_BLOCK)
    idx_v = idx_p[1] + PLAYER_BLOCK
    return n_board, idx_gpub, idx_p, idx_v, idx_v + n_value

JOINT_OBS_SPEC = {
    "tiles": ((N_TILE, spec.C_TILE), torch.float32),
    "products": ((NP, C_PRODJ), torch.float32),
    "gpub": ((C_GPUB,), torch.float32),
    "units": ((P, U, C_UNIT2), torch.float32),
    "unit_last_verb": ((P, U), torch.int64),   # 0 = none, else verb+1
    "readers": ((P, NP, C_READER), torch.float32),
    "shed": ((P, C_SHED), torch.float32),
    "unit_active": ((P, U), torch.bool),
    "unit_tile": ((P, U), torch.long),
}


def build_attention_mask(device, board_grid, n_value=1):
    """[T,T] bool, True = query row may attend key column."""
    _, idx_gpub, idx_p, idx_v, t = token_layout(board_grid, n_value)
    m = torch.zeros(t, t, dtype=torch.bool, device=device)
    S = slice(0, idx_gpub + 1)
    m[S, S] = True
    for p in range(P):
        blk = slice(idx_p[p], idx_p[p] + PLAYER_BLOCK)
        m[blk, S] = True
        m[blk, blk] = True
    m[idx_v:, :] = True                # V token(s) read everything
    m[:idx_v, idx_v:] = False          # nothing reads V (incl. V-to-V is fine:
    return m                           # rows idx_v: keep True on each other)


# ---------------------------------------------------------------- encoder


def encode_joint(env):
    """TorchVecEnv state -> game-shaped joint obs dict [N, ...]."""
    N, d = env.N, env.device
    day = env._day_t                       # device scalar (compile/graph safe)
    ck = env._clock                        # [t, day, hour, sin, cos, remaining]

    f, occ = tile_features(env, day)
    from .torch_obs import OCC_CHANNEL
    f[..., OCC_CHANNEL] = occ                       # occupancy is public in v2
    tiles = f.reshape(N, N_TILE, spec.C_TILE)

    # products (public): 0 price/base | 1 inventory deviation / T | 2 log-price
    # | 3 base/250 | 4 buyable flag | 5 town demand per day | 6 seed cost
    price = env.prices()                            # [N,NP]
    base = env.m_base.float()
    prod = torch.zeros(N, NP, C_PRODJ, dtype=torch.float32, device=d)
    prod[..., 0] = price.float() / base
    prod[..., 1] = ((10_000 - env.minv).float() / env.m_T.float()).clamp(-3, 3)
    prod[..., 2] = _money_feat(price.float())
    prod[..., 3] = (base / 250.0).view(1, NP)
    prod[..., 4] = env.buyable_vec.view(1, NP)
    demand = (env.shops.float() @ env.shop_demand.float()) * 6.0 \
        + env.center_demand.float().view(1, NP)
    # absorption/day, linear and strictly bounded. Max = 8 single-product
    # shops (2x consumption: 8*12=96) + town centre 1 = 97. Linear (not log)
    # so it stays dimensionally comparable to the linear stock/production
    # features the model must weigh it against.
    prod[..., 5] = demand / MAX_TOWN_DEMAND
    prod[..., 6] = env.seedcost_vec.view(1, NP)

    # globals (public): 0 day | 1 hour | 2-3 hour sin/cos | 4 elapsed
    # | 5-6 money p0/p1 | 7 money diff | 8-9 quadrants | 10-11 next land cost
    # | 12-13 hires today | 14-15 hands active | 16 shops unlocked
    # | 17 turns remaining | 18.. per-shop-type counts
    g = torch.zeros(N, C_GPUB, dtype=torch.float32, device=d)
    money = env.money.float()
    g[:, 0] = ck[:, 1]                       # per-env local day
    g[:, 1] = ck[:, 2]
    g[:, 2] = ck[:, 3]
    g[:, 3] = ck[:, 4]
    g[:, 4] = ck[:, 0]
    g[:, 5] = _money_feat(money[:, 0])
    g[:, 6] = _money_feat(money[:, 1])
    # signed log, not a clamp: this is the closest thing to the win condition
    # and the critic must predict its magnitude under margin/econ rewards. A
    # hard clamp made "ahead by 10k" and "ahead by 40k" identical inputs.
    diff = money[:, 0] - money[:, 1]
    g[:, 7] = torch.sign(diff) * _log_feat(diff.abs(), 5000.0)
    g[:, 8] = env.quads[:, 0].float() / 4.0
    g[:, 9] = env.quads[:, 1].float() / 4.0
    n_extra = (env.quads - 1).clamp(0, 2)
    nxt = env.land_prices.gather(0, n_extra.reshape(-1)).reshape(N, P).float() / 4000.0
    nxt = torch.where(env.quads < 4, nxt, torch.zeros_like(nxt))
    g[:, 10] = nxt[:, 0]
    g[:, 11] = nxt[:, 1]
    g[:, 12] = env.hires_today[:, 0].float() / spec.MAX_HANDS
    g[:, 13] = env.hires_today[:, 1].float() / spec.MAX_HANDS
    g[:, 14] = env.n_hands[:, 0].float() / spec.MAX_HANDS
    g[:, 15] = env.n_hands[:, 1].float() / spec.MAX_HANDS
    g[:, 16] = env.shops.sum(-1).float() / 8.0
    g[:, 17] = ck[:, 5]
    g[:, N_GPUB_SCALAR:] = env.shops.float() / 8.0   # up to 8 of one type

    active_u = torch.arange(U, device=d).view(1, 1, U) < (1 + env.n_hands).unsqueeze(-1)
    un = torch.zeros(N, P, U, C_UNIT2, dtype=torch.float32, device=d)
    px = (env.pos.clamp(min=0) % 10).float()
    py = (env.pos.clamp(min=0) // 10).float()
    un[..., 0] = torch.where(active_u, px / 9.0, torch.zeros_like(px))
    un[..., 1] = torch.where(active_u, py / 9.0, torch.zeros_like(py))
    un[:, :, 0, 2].fill_(1.0)      # fill_ kernel: capture-safe scalar write
    shed_adj = env.is_shed_tile.gather(0, env.pos.clamp(min=0).reshape(-1)) \
        .reshape(N, P, U) & active_u
    un[..., 3] = shed_adj.float()
    total = env.uinv.sum(-1).float()
    un[..., 4] = torch.where(active_u, _log_feat(total, 20.0), torch.zeros_like(total))
    un[..., 5] = torch.where(active_u,
                             torch.arange(U, device=d).view(1, 1, U).float() / U,
                             torch.zeros(N, P, U, device=d))
    un[..., 6:6 + NI] = torch.where(active_u.unsqueeze(-1),
                                    _log_feat(env.uinv.float(), 10.0),
                                    torch.zeros_like(env.uinv, dtype=torch.float32))
    # obs v3 last-intent memory: what this unit committed to last turn.
    # Measured on the champion: 54.5% of hand-turns re-decide an intention
    # the policy cannot see; the median overwrite lands ONE turn after the
    # intention formed, and 37% of walks never arrive. dx/dy/dist give the
    # walk's remaining geometry; streak is how long it has held.
    CU = spec.C_UNIT
    lg = (env.last_gate > 0) & active_u
    z3 = torch.zeros_like(px)
    tx = (env.last_target.clamp(min=0) % 10).float()
    ty = (env.last_target.clamp(min=0) // 10).float()
    un[..., CU] = lg.float()
    un[..., CU + 1] = torch.where(lg, (tx - px) / 9.0, z3)
    un[..., CU + 2] = torch.where(lg, (ty - py) / 9.0, z3)
    un[..., CU + 3] = torch.where(lg, ((tx - px).abs() + (ty - py).abs())
                                  / 18.0, z3)
    un[..., CU + 4] = torch.where(lg, _log_feat(env.last_streak.float(), 8.0),
                                  z3)

    stock = env.shed[:, :, :NP].float()
    rd = torch.zeros(N, P, NP, C_READER, dtype=torch.float32, device=d)
    rd[..., 0] = stock / 100.0
    dumped = env.minv.unsqueeze(1) + env.shed[:, :, :NP]
    marg = env.prices(dumped.reshape(N * P, NP)).reshape(N, P, NP).float() \
        / base.view(1, 1, NP)
    rd[..., 1] = torch.where(stock > 0, marg, torch.zeros_like(marg))
    seeds5 = torch.zeros(N, P, NP, device=d)
    seeds5[:, :, :NC] = _log_feat(env.seeds.float(), 10.0)   # seeds ignore shed cap
    rd[..., 2] = seeds5
    shed_total = env.shed.sum(-1).float()
    rd[..., 3] = (shed_total / 100.0).unsqueeze(-1).expand_as(rd[..., 3])
    rd[..., 4] = ((env.shed_capacity - shed_total) / 100.0).unsqueeze(-1) \
        .expand_as(rd[..., 4])
    rd[..., 5] = (stock > 0).float()
    # linear seed pool: dual-scale with the log channel — log(ref 10) resolves
    # 0-20 planting logistics, linear /SEED_MAX resolves bulk inventory
    rd[..., 6][:, :, :NC] = env.seeds.float() / spec.SEED_MAX
    # obs v3: my estimate of the OPPONENT's hidden holdings of this product
    # (shed + carried), maintained by the env's public-info tracker. Same
    # ref as the shed/carried counts so "they hold ~10" reads at the same
    # activation scale as "I hold ~10". Channel 8 is their SELLING RATE, a
    # decaying average of the per-step volume the same tracker reconstructs
    # (2026-09-15; it was a reserved all-zero channel before, earmarked for a
    # coins residual that was never built). Level and flow answer different
    # questions: how much they are sitting on, versus whether they are
    # dumping it right now.
    rd[..., 7] = _log_feat(env.opp_est, 10.0)
    if getattr(env, "opp_sell_feat", True):
        rd[..., OPP_SELL_CH] = _log_feat(env.opp_sell, 2.0)

    # shed (private container view): 0..11 per-item stock — the ONLY place
    # animals sitting in the shed are itemized | 12 total | 13 free space
    # | 14 any-animal flag (salience for the buy->pickup->place chain)
    sh = torch.zeros(N, P, C_SHED, dtype=torch.float32, device=d)
    sh[..., :NI] = _log_feat(env.shed.float(), 10.0)
    sh[..., NI] = shed_total / 100.0
    sh[..., NI + 1] = (env.shed_capacity - shed_total) / 100.0
    sh[..., NI + 2] = (env.shed[:, :, NP:].sum(-1) > 0).float()

    return {
        "tiles": tiles, "products": prod, "gpub": g,
        "units": un, "readers": rd, "shed": sh,
        "unit_last_verb": torch.where(lg, env.last_verb + 1,
                                      torch.zeros_like(env.last_verb)),
        "unit_active": active_u,
        # inactive slots get the reserved NULL_POS row, not tile 0
        "unit_tile": torch.where(env.pos >= 0, env.pos,
                                 torch.full_like(env.pos, spec.NULL_POS)).long(),
    }


def encode_joint_masks(env):
    return encode_joint(env), compute_masks_t(env)


# ------------------------------------------------------------------ model

_BUY_IDX = [spec.PRODUCT_LIST.index(p) for p in spec.BUYABLE]



NV = spec.N_VERBS
_BUY_IDX = spec._BUY_IDX

# --------------------------------------------------------------------------
# [lo, hi] boundary-collapsed discretized logistic mixtures
# --------------------------------------------------------------------------


def _mix_params2(params, lo, hi, k, smin, smax):
    """params [..., 3k] -> (mix_logits, mean in [lo, hi], scale, inv_scale).
    fp32 ALWAYS (see module docstring)."""
    mix_logits, raw_mean, raw_scale = params.float().split(k, dim=-1)
    lo_f = lo.to(torch.float32).unsqueeze(-1)
    hi_f = hi.to(torch.float32).unsqueeze(-1)
    mean = lo_f + torch.sigmoid(raw_mean) * (hi_f - lo_f)
    log_scale = smin + torch.sigmoid(raw_scale) * (smax - smin)
    return mix_logits, mean, torch.exp(log_scale), torch.exp(-log_scale)


def mix_sample2(params, lo, hi, k, smin, smax, deterministic=False):
    """O(k) analytic draw: Gumbel-max component, logistic inverse-CDF,
    round, clamp to [lo, hi] — exactly what mix_logp_at2/mix_grid2 score."""
    mix_logits, mean, scale, _ = _mix_params2(params, lo, hi, k, smin, smax)
    if deterministic:
        comp = mix_logits.argmax(dim=-1, keepdim=True)
        x = mean.gather(-1, comp).squeeze(-1)
    else:
        e = torch.empty_like(mix_logits).exponential_()
        comp = (mix_logits - e.log()).argmax(dim=-1, keepdim=True)
        mean_c = mean.gather(-1, comp).squeeze(-1)
        scale_c = scale.gather(-1, comp).squeeze(-1)
        u = torch.rand_like(mean_c).clamp(1e-6, 1.0 - 1e-6)
        x = mean_c + scale_c * (u.log() - (-u).log1p())
    n = x.round().long()
    return torch.minimum(torch.maximum(n, lo.long()), hi.long())


def mix_logp_at2(params, n, lo, hi, k, smin, smax):
    """Closed-form logp of counts n, O(k). Cell lo absorbs the lower tail,
    cell hi the upper. Must agree with mix_grid2 gathered at n."""
    mix_logits, mean, _, inv_scale = _mix_params2(params, lo, hi, k, smin, smax)
    nf = n.to(torch.float32).unsqueeze(-1)
    z_hi = (nf + 0.5 - mean) * inv_scale
    z_lo = (nf - 0.5 - mean) * inv_scale
    at_hi = (n >= hi).unsqueeze(-1)
    at_lo = (n <= lo).unsqueeze(-1)
    cdf_hi = torch.where(at_hi, torch.ones_like(z_hi), torch.sigmoid(z_hi))
    cdf_lo = torch.where(at_lo, torch.zeros_like(z_lo), torch.sigmoid(z_lo))
    prob = (cdf_hi - cdf_lo).clamp_min(1e-8)
    return torch.logsumexp(F.log_softmax(mix_logits, dim=-1) + prob.log(), dim=-1)


@torch.compiler.disable
def mix_grid2(params, lo, hi, k, smin, smax, grid_max):
    """Exact log-probs on the 0..grid_max grid; counts outside [lo, hi] are
    -inf. UPDATE-TIME ONLY (entropy/KL need the grid).

    PINNED EAGER (torch.compiler.disable): inductor miscompiles this
    function's lowering — measured 8.97e-2 logp error standalone (fp32 AND
    bf16, identical -> broken codegen not precision) degrading to NaN when
    fused into _distributions. Reproduced on H100 + torch 2.11 (nan_hunt
    job 1753160: eager-mix_grid2 variant CLEAN, every NaN site was a
    mix_grid2 call) and on torch 2.5.1 with the k=4 graph (expV2ref);
    k=8 graphs happened to dodge the bad lowering. Probability math never
    meets the compiler — same philosophy as the fp32 forcing above."""
    Gn = grid_max + 1
    mix_logits, mean, _, inv_scale = _mix_params2(params, lo, hi, k, smin, smax)
    grid = torch.arange(Gn, device=params.device, dtype=torch.float32)
    gview = grid.view(*([1] * (params.dim() - 1)), 1, -1)
    z_hi = (gview + 0.5 - mean.unsqueeze(-1)) * inv_scale.unsqueeze(-1)
    z_lo = (gview - 0.5 - mean.unsqueeze(-1)) * inv_scale.unsqueeze(-1)
    cdf_hi = torch.sigmoid(z_hi)
    cdf_lo = torch.sigmoid(z_lo)
    gi = torch.arange(Gn, device=params.device)
    at_lo = (gi.view(*([1] * lo.dim()), -1) <= lo.unsqueeze(-1))
    at_hi = (gi.view(*([1] * hi.dim()), -1) >= hi.unsqueeze(-1))
    cdf_lo = torch.where(at_lo.unsqueeze(-2), torch.zeros_like(cdf_lo), cdf_lo)
    cdf_hi = torch.where(at_hi.unsqueeze(-2), torch.ones_like(cdf_hi), cdf_hi)
    prob = (cdf_hi - cdf_lo).clamp_min(1e-8)
    mix_logp = F.log_softmax(mix_logits, dim=-1).unsqueeze(-1)
    grid_logp = torch.logsumexp(mix_logp + prob.log(), dim=-2)
    legal = (gi.view(*([1] * lo.dim()), -1) >= lo.unsqueeze(-1)) \
        & (gi.view(*([1] * hi.dim()), -1) <= hi.unsqueeze(-1))
    grid_logp = grid_logp.masked_fill(~legal, -1e9)
    return F.log_softmax(grid_logp, dim=-1)


AMOUNT_STAT_Q = 8      # stratified quantile points for sampled entropy/KL
MIX_HEADS2 = ("unit_amount", "sell_amount", "buy_amount",
              "seed_amount", "animal_amount")


@torch.compiler.disable
def mix_points(params, lo, hi, k, smin, smax, Q=AMOUNT_STAT_Q):
    """PINNED EAGER like mix_grid2: searchsorted/gather compound on
    probability internals — the doctrine after the mix_grid2 miscompile.

    Q stratified sample points of the discretized mixture, detached.

    Exact compound inverse-CDF at strata u_q=(q+.5)/Q: pick the component
    whose cumulative weight covers u, take the within-component logistic
    quantile, round, clamp. Deterministic given params — OWL's
    entropy_ship_quantiles pattern. Returns [..., Q] long."""
    with torch.no_grad():
        mix_logits, mean, scale, _ = _mix_params2(params, lo, hi, k, smin, smax)
        w = torch.softmax(mix_logits, -1)
        cum = w.cumsum(-1).clamp(max=1.0)
        u = (torch.arange(Q, device=params.device, dtype=torch.float32) + 0.5) / Q
        u = u.expand(*cum.shape[:-1], Q).contiguous()
        comp = torch.searchsorted(cum.contiguous(), u).clamp(max=k - 1)
        cum_prev = torch.cat([torch.zeros_like(cum[..., :1]), cum[..., :-1]], -1)
        w_c = w.gather(-1, comp).clamp_min(1e-8)
        v = ((u - cum_prev.gather(-1, comp)) / w_c).clamp(1e-6, 1.0 - 1e-6)
        m_c = mean.gather(-1, comp)
        s_c = scale.gather(-1, comp)
        x = m_c + s_c * (v.log() - (-v).log1p())
        n = x.round().long()
        return torch.minimum(torch.maximum(n, lo.long().unsqueeze(-1)),
                             hi.long().unsqueeze(-1))


def mix_entropy_est(params, lo, hi, k, smin, smax, Q=AMOUNT_STAT_Q):
    """H ~= -(1/Q) sum log p(x_q) at own stratified points (detached points,
    live params — the gradient is the stratified -E[grad log p] estimator;
    exactness is irrelevant at ent_coef 1e-6, this is 95% a logging value)."""
    q = mix_points(params, lo, hi, k, smin, smax, Q)
    lp = mix_logp_at2(params.unsqueeze(-2), q, lo.unsqueeze(-1),
                      hi.unsqueeze(-1), k, smin, smax)
    return -lp.mean(-1)


def mix_pack(params, action, lo, hi, k, smin, smax):
    """Sampled-mode stand-in for the grid: [..., 3k+4] =
    [lp(action) | ent_est | params(3k) | lo | hi]. Everything the loss and
    the teacher-KL need, ~25x smaller than a 101-cell grid."""
    lp = mix_logp_at2(params, action, lo, hi, k, smin, smax)
    ent = mix_entropy_est(params, lo, hi, k, smin, smax)
    return torch.cat([lp.unsqueeze(-1), ent.unsqueeze(-1), params.float(),
                      lo.float().unsqueeze(-1), hi.float().unsqueeze(-1)], -1)


def init_mixture_anchored_(head, k, n_groups=1):
    """Anchored init on [lo, hi]: component means evenly spaced across the
    range, moderate scales (see model.init_mixture_bias_ for the history).
    For EARNING amounts (sell) and unit transfer counts only — on purchase
    amounts an even spread means a committed buy averages HALF THE RANGE
    (measured: seed commits of 100 packets, broke by day 1 — see
    init_mixture_log_)."""
    with torch.no_grad():
        b = head.out.bias.view(n_groups, 3 * k)
        fr = (2.0 * torch.arange(k, dtype=torch.float32) + 1.0) / (2.0 * k)
        b[:, k:2 * k] = torch.log(fr / (1.0 - fr))
        b[:, 2 * k:] = 0.8


def init_mixture_log_(head, k, n_groups=1, lo_frac=0.01, hi_frac=0.30,
                      weight_span=1.5):
    """Purchase-amount init: log-spaced anchors over SMALL fractions of the
    range with DESCENDING component weights, so a committed purchase is
    usually 1-3 units and rarely large (v1's budget-mixture shape, which
    belongs on the conditional amounts — the gate owns zero).

    Why both parts matter (measured, 256-env probes): even-spread anchors
    put committed means at mid-range (seed commits of 100 packets) — broke
    by day 1 (3000 -> 7 coins), and the policy's only escape was welding
    the gates shut (the g5 entropy collapse, quads 2->1, animals never).
    Log anchors alone with softened gates rebalanced amount vs frequency
    and STILL went broke (same total flow). Survivability is the product
    gate_rate x E[amount] x price, budgeted per head in __init__ against
    the 3000-coin bankroll and day-2 first income."""
    with torch.no_grad():
        b = head.out.bias.view(n_groups, 3 * k)
        b[:, :k] = torch.linspace(weight_span, -weight_span, k)
        fr = torch.logspace(math.log10(lo_frac), math.log10(hi_frac), k)
        b[:, k:2 * k] = torch.log(fr / (1.0 - fr))
        b[:, 2 * k:] = torch.linspace(-1.0, 0.8, k)


# --------------------------------------------------------------------------
# generic joint logp/entropy + teacher KL over a logp-grid dict
# --------------------------------------------------------------------------

HEAD_ORDER = ("unit_gate", "unit_verb", "unit_target", "unit_amount",
              "sell_gate", "sell_amount", "buy_gate", "buy_amount",
              "seed_gate", "seed_amount", "animal_gate", "animal_amount",
              "hire", "land_stage")


def joint_logp_entropy2(logp_full, actions, used, sampled=False):
    total_lp = 0.0
    total_ent = 0.0
    for head in HEAD_ORDER:
        lp = logp_full[head]
        u = used[head].to(lp.dtype)
        if sampled and head in MIX_HEADS2:
            # mix_pack layout: [...,0]=lp(action), [...,1]=ent estimate
            picked = lp[..., 0]
            ent = lp[..., 1]
        else:
            act = actions[head]
            picked = lp.gather(-1, act.long().unsqueeze(-1)).squeeze(-1)
            ent = categorical_entropy(lp)
        total_lp = total_lp + (picked * u).sum(-1)
        total_ent = total_ent + (ent * u).sum(-1)
        # zero-grad anchor: DDP find_unused_parameters=False must never see
        # an unused head, even in a minibatch with e.g. no committed buys
        total_lp = total_lp + lp.sum(dim=tuple(range(1, lp.dim()))) * 0.0
    return total_lp, total_ent


def teacher_kl2(teacher_logp, student_logp, used, sampled=False,
                mix_k=8, smin=-3.0, smax=3.5):
    """Sum over used head entries of KL(teacher || student), per row.

    sampled mode (amount heads carry mix_pack, not grids): KL estimated at
    the TEACHER's stratified quantile points — (1/Q) sum [log t - log s],
    both closed-form O(k). Unbiased up to stratification; gradient into the
    student matches the full KL's in expectation."""
    total = 0.0
    for head in HEAD_ORDER:
        t = teacher_logp[head]
        s = student_logp[head]
        u = used[head].to(torch.float32)
        if sampled and head in MIX_HEADS2:
            t = t.float()
            tp = t[..., 2:2 + 3 * mix_k]
            sp = s[..., 2:2 + 3 * mix_k].float()
            lo = t[..., -2]
            hi = t[..., -1]
            q = mix_points(tp, lo, hi, mix_k, smin, smax)
            t_qlp = mix_logp_at2(tp.unsqueeze(-2), q, lo.unsqueeze(-1),
                                 hi.unsqueeze(-1), mix_k, smin, smax)
            s_qlp = mix_logp_at2(sp.unsqueeze(-2), q, lo.unsqueeze(-1),
                                 hi.unsqueeze(-1), mix_k, smin, smax)
            kl = (t_qlp - s_qlp).mean(-1)
        else:
            p = t.exp()
            kl = (p * (t.clamp_min(-1e9) - s.clamp_min(-1e9))).sum(-1)
        total = total + (kl * u).sum(-1)
    return total


# --------------------------------------------------------------------------
# model
# --------------------------------------------------------------------------


class Mlp(nn.Module):
    def __init__(self, c_in, d):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(c_in, d), nn.GELU(), nn.Linear(d, d))

    def forward(self, x):
        return self.net(x)


class KfarmNet2(nn.Module):
    ACTION_SPEC = spec.ACTION_SPEC2
    MASK_SPEC = spec.MASK_SPEC2
    MASK_LONG_KEYS = spec.MASK_LONG_KEYS
    OBS_SPEC = JOINT_OBS_SPEC
    teacher_kl = staticmethod(teacher_kl2)
    encode = staticmethod(encode_joint)

    def __init__(self, cfg):
        super().__init__()
        # exploration floors per head (see floor_mix); set by the trainer
        self.explore_floor = {}
        cfg.validate()
        self.cfg = cfg
        d = cfg.embed_dim
        self.k = getattr(cfg, "mixture_k", 8)
        self.smin = cfg.sell_log_scale_min
        self.smax = cfg.sell_log_scale_max
        # "sampled": amount heads skip grid enumeration at update time —
        # ratio logp closed-form, entropy/teacher-KL at stratified quantile
        # points (mix_pack). Removes the dominant update+teacher cost and
        # retires the mix_grid2 path entirely. "exact" = full grids.
        self.sampled = getattr(cfg, "amount_stats", "exact") == "sampled"
        # board_grid 10: per-tile trunk tokens, pointer K/V from trunk
        # hiddens (contextual keys). board_grid 5: conv-pooled board context
        # (T 273 -> 123, ~2.5x trunk) with the pointer's K/V built OUTSIDE
        # the trunk from raw per-tile stems (content-aware, context-free
        # keys -- the query carries the context). Ladder identical.
        self.board_grid = getattr(cfg, "board_grid", 10)
        assert self.board_grid in (10, 5), "v2 supports board_grid 10 or 5"
        (self.n_board, self.idx_gpub, self.idx_p, self.idx_v,
         self.t_joint) = token_layout(self.board_grid, 1)

        stem = lambda c: Mlp(c, d)
        if self.board_grid == 10:
            self.stem_tile = stem(spec.C_TILE)
        else:
            # conv board encoder (joint.py's grid-5 stem): stride-2 stage,
            # 3x3 kernels mix across patch boundaries before tokenization
            self.conv_board = nn.Sequential(
                nn.Conv2d(spec.C_TILE, d, 3, stride=2, padding=1), nn.GELU(),
                nn.Conv2d(d, d, 3, padding=1))
            self.board_pos_emb = nn.Embedding(self.board_grid ** 2, d)
            self.ptr_tile_stem = stem(spec.C_TILE)   # stem-key pointer
        self.stem_product = stem(C_PRODJ)
        self.stem_gpub = stem(C_GPUB)
        self.stem_unit = stem(C_UNIT2)
        # obs v3: last-verb identity, zero-init so migrated checkpoints
        # behave bit-identically until the feature is learned into
        self.lastverb_emb = nn.Embedding(spec.N_VERBS + 1, d)
        nn.init.zeros_(self.lastverb_emb.weight)
        self.stem_reader = stem(C_READER)
        self.stem_shed = stem(C_SHED)
        self.pos_emb = nn.Embedding(G + 1, d)     # +1: NULL_POS padding row
        self.side_emb = nn.Embedding(P, d)
        self.product_emb = nn.Embedding(NP, d)
        self.slot_emb = nn.Embedding(U, d)
        self.type_emb = nn.Embedding(8, d)
        self.plan_token = nn.Parameter(torch.zeros(1, 1, d))
        self.value_token = nn.Parameter(torch.zeros(1, 1, d))

        self.blocks = nn.ModuleList(
            [Block(d, cfg.n_heads, cfg.mlp_ratio, cfg.depth)
             for _ in range(cfg.depth)])
        self.ln_f = nn.LayerNorm(d)
        self.register_buffer(
            "attn_mask",
            build_attention_mask(torch.device("cpu"), self.board_grid, 1),
            persistent=False)

        mix_out = 3 * self.k
        # unit ladder
        self.u_stream = Mlp(4 * d, d)
        hh = getattr(cfg, "head_hidden", True)
        self.head_gate = Head(d, d, 2, hh)
        self.head_verb = Head(d, d, NV, hh)
        self.verb_emb = nn.Embedding(NV, d)
        # pointer target (OWL DiscreteTargetsActor): LayerNormed source/target
        # streams -> Q/K logits; the SELECTED tile's V (output-projected) is
        # added back into the source stream, then a small FF block refines it
        # before the amount head.
        self.ptr_src_norm = nn.LayerNorm(d)
        self.ptr_tgt_norm = nn.LayerNorm(d)
        self.ptr_q = nn.Linear(d, d)
        self.ptr_k = nn.Linear(d, d)
        self.ptr_v = nn.Linear(d, d)
        self.ptr_out = nn.Linear(d, d)
        self.amt_norm = nn.LayerNorm(d)
        self.amt_ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(),
                                    nn.Linear(2 * d, d))
        self.head_amount = Head(d, d, mix_out, hh)
        # farm: per-reader streams, per-species groups off the shed stream
        self.f_stream = Mlp(4 * d, d)
        self.head_sell_gate = Head(d, d, 2, hh)
        self.head_sell_amt = Head(d, d, mix_out, hh)
        self.head_buy_gate = Head(d, d, 2, hh)
        self.head_buy_amt = Head(d, d, mix_out, hh)
        self.head_seed_gate = Head(d, d, 2, hh)
        self.head_seed_amt = Head(d, d, mix_out, hh)
        self.a_stream = Mlp(3 * d, d)
        self.head_animal_gate = Head(d, d, NA * 2, hh)
        self.head_animal_amt = Head(d, d, NA * mix_out, hh)
        self.hl_stream = Mlp(3 * d, d)
        self.head_hire = Head(d, d, spec.N_HIRE, hh)
        self.head_land = Head(d, d, spec.N_LAND, hh)
        # critic (dense-reward linear) + margin aux
        self.head_value = Head(d, d, 2, hh)
        self.head_margin = Head(d, d, 1, hh)

        self._dist_infer = None
        _orthogonal_(self, gain=math.sqrt(2))
        scale = 1.0 / math.sqrt(2 * cfg.depth)
        with torch.no_grad():
            for blk in self.blocks:
                blk.attn.out_proj.weight.mul_(scale)
                blk.ff[2].weight.mul_(scale)
        # near-uniform start: zero every head's output layer (+ critic: with
        # sparse/shaped rewards a random V makes early advantages critic
        # noise) and the pointer QUERY (uniform targets over legal at init)
        for h in (self.head_gate, self.head_verb, self.head_amount,
                  self.head_sell_gate, self.head_sell_amt,
                  self.head_buy_gate, self.head_buy_amt,
                  self.head_seed_gate, self.head_seed_amt,
                  self.head_animal_gate, self.head_animal_amt,
                  self.head_hire, self.head_land,
                  self.head_value, self.head_margin):
            nn.init.zeros_(h.out.weight)
            nn.init.zeros_(h.out.bias)
        nn.init.zeros_(self.ptr_q.weight)
        nn.init.zeros_(self.ptr_q.bias)
        # zero the V out-projection: the amount stream starts independent of
        # the (still-random) tile embeddings; gradients open the channel
        nn.init.zeros_(self.ptr_out.weight)
        nn.init.zeros_(self.ptr_out.bias)
        for h, groups in ((self.head_amount, 1), (self.head_sell_amt, 1)):
            init_mixture_anchored_(h, self.k, groups)
        # REVERTED BUDGETS (2026-08-25): the tight caps (hi_frac 0.04-0.10,
        # land -5) were an overcorrection. Evidence: day-1 bankruptcy is
        # historically normal and survivable (old arch init: money=1 after
        # day 1, later learned quads 3.9 + herds); the weld happened under
        # BOTH inits (g5 upd-85, expV2b upd-50) so tightening bought no
        # protection; and the husbandry autopsy showed herds starving
        # because a rare wheat commit bought ~3 units instead of ~50 — the
        # tails ARE the exploration. Descending weights keep the typical
        # commit small; the tail must reach useful volumes.
        init_mixture_log_(self.head_seed_amt, self.k, 1,
                          lo_frac=0.005, hi_frac=0.30)
        init_mixture_log_(self.head_buy_amt, self.k, 1,
                          lo_frac=0.01, hi_frac=0.40)
        init_mixture_log_(self.head_animal_amt, self.k, NA,
                          lo_frac=0.01, hi_frac=0.10)
        with torch.no_grad():
            # unit gate: idle labor is almost never right; explore acting
            self.head_gate.out.bias.data[1] = 2.0
            self.head_buy_gate.out.bias.data[1] = -3.0
            self.head_seed_gate.out.bias.data[1] = -3.0
            ab = self.head_animal_gate.out.bias.data.view(NA, 2)
            ab[:, 1] = -3.0
            # land is staged (option k = buy-next when owning k quads); each
            # stage starts at the old arch's proven -2.5 (~20%/turn proposed;
            # engine clamps by money). The -5 "bankroll protection" era cut
            # land exploration 10x and land went unlearned in every arm; in a
            # fast-converging net the init rates ARE the exploration budget.
            self.head_land.out.bias.data[1:] = -2.5
            self.head_hire.out.bias.data[1:] = -4.0

    # ------------------------------------------------------------- trunk

    def _trunk(self, obs):
        B = obs["tiles"].shape[0]
        d = self.cfg.embed_dim
        if self.board_grid == 10:
            side = torch.repeat_interleave(self.side_emb.weight, G, dim=0)
            t_board = self.stem_tile(obs["tiles"]) \
                + self.pos_emb.weight[:G].repeat(2, 1).unsqueeze(0) \
                + side.unsqueeze(0) + self.type_emb.weight[0]
        else:
            g2 = self.board_grid ** 2
            tv = obs["tiles"].view(B * P, 10, 10, spec.C_TILE) \
                .permute(0, 3, 1, 2)
            hb = self.conv_board(tv).flatten(2).transpose(1, 2)  # [B*P, g2, d]
            side = torch.repeat_interleave(self.side_emb.weight, g2, dim=0)
            t_board = hb.reshape(B, P * g2, d) \
                + self.board_pos_emb.weight.repeat(2, 1).unsqueeze(0) \
                + side.unsqueeze(0) + self.type_emb.weight[0]
        t_prod = self.stem_product(obs["products"]) \
            + self.product_emb.weight.unsqueeze(0) + self.type_emb.weight[1]
        t_gpub = self.stem_gpub(obs["gpub"]).unsqueeze(1) + self.type_emb.weight[2]

        per_player = []
        for p in range(P):
            act = obs["unit_active"][:, p].unsqueeze(-1).float()
            t_unit = self.stem_unit(obs["units"][:, p]) * act \
                + self.slot_emb.weight.unsqueeze(0) \
                + self.pos_emb(obs["unit_tile"][:, p]) \
                + self.lastverb_emb(obs["unit_last_verb"][:, p]) \
                + self.side_emb.weight[p] + self.type_emb.weight[3]
            t_read = self.stem_reader(obs["readers"][:, p]) \
                + self.product_emb.weight.unsqueeze(0) \
                + self.side_emb.weight[p] + self.type_emb.weight[4]
            t_shed = self.stem_shed(obs["shed"][:, p]).unsqueeze(1) \
                + self.side_emb.weight[p] + self.type_emb.weight[5]
            t_plan = self.plan_token.expand(B, 1, d) + self.side_emb.weight[p] \
                + self.type_emb.weight[6]
            per_player.append(torch.cat([t_unit, t_read, t_shed, t_plan], dim=1))
        t_val = self.value_token.expand(B, 1, d) + self.type_emb.weight[7]

        x = torch.cat([t_board, t_prod, t_gpub,
                       per_player[0], per_player[1], t_val], dim=1)
        mask = self.attn_mask.to(x.device)
        for blk in self.blocks:
            x = blk(x, attn_mask=mask)
        x = self.ln_f(x)

        ip = self.idx_p
        board_h = x[:, :self.n_board]                       # [B, 200, d]
        gpub_h = x[:, self.idx_gpub]
        unit_h = torch.stack([x[:, ip[p]:ip[p] + U] for p in range(P)], 1)
        read_h = torch.stack(
            [x[:, ip[p] + U:ip[p] + U + NP] for p in range(P)], 1)
        shed_h = torch.stack([x[:, ip[p] + U + NP] for p in range(P)], 1)
        plan_h = torch.stack([x[:, ip[p] + U + NP + 1] for p in range(P)], 1)
        val_h = x[:, self.idx_v]
        return board_h, gpub_h, unit_h, read_h, shed_h, plan_h, val_h

    def _streams(self, obs):
        """Trunk -> row-shaped streams (row = 2*game + seat)."""
        B = obs["tiles"].shape[0]
        rows = 2 * B
        d = self.cfg.embed_dim
        (board_h, gpub_h, unit_h, read_h, shed_h, plan_h,
         val_h) = self._trunk(obs)
        if self.board_grid == 10:
            # own-farm tile hiddens per row: seat p's board block
            tiles_r = board_h.view(B, P, G, d).reshape(rows, G, d)
        else:
            # stem-key pointer: 100 K/V candidates from RAW per-tile
            # features + position, outside the trunk (content, no context)
            tf = obs["tiles"].view(B, P, G, -1).reshape(rows, G, -1)
            tiles_r = self.ptr_tile_stem(tf) \
                + self.pos_emb.weight[:G].unsqueeze(0)
        gpub_r = gpub_h.unsqueeze(1).expand(-1, P, -1).reshape(rows, d)
        shed_r = shed_h.reshape(rows, d)
        plan_r = plan_h.reshape(rows, d)
        ctx = torch.cat([gpub_r, shed_r, plan_r], -1)             # [R, 3d]
        us = self.u_stream(torch.cat(
            [unit_h.reshape(rows, U, d),
             ctx.unsqueeze(1).expand(-1, U, -1)], -1))            # [R, U, d]
        fs = self.f_stream(torch.cat(
            [read_h.reshape(rows, NP, d),
             ctx.unsqueeze(1).expand(-1, NP, -1)], -1))           # [R, NP, d]
        a_s = self.a_stream(ctx)                                  # [R, d]
        hl = self.hl_stream(ctx)                                  # [R, d]
        return tiles_r, us, fs, a_s, hl, val_h

    # -------------------------------------------------------------- heads

    def _gate_mask(self, masks, unit_active):
        R = unit_active.shape[0]
        d = unit_active.device
        m = torch.zeros(R, U, 2, dtype=torch.bool, device=d)
        m[..., 0] = True
        m[..., 1] = masks["unit_verb"].any(-1)
        return m

    def _target_logits(self, us1, tiles_r, verb, masks):
        dk = self.cfg.embed_dim
        q = self.ptr_q(self.ptr_src_norm(us1))                    # [R, U, d]
        k = self.ptr_k(self.ptr_tgt_norm(tiles_r))                # [R, G, d]
        logits = q @ k.transpose(1, 2) / math.sqrt(dk)            # [R, U, G]
        tmask = masks["tile_verb"].gather(
            1, verb.unsqueeze(-1).expand(-1, -1, G))              # [R, U, G]
        # all-false rows (pass units): keep one legal cell so log_softmax
        # stays finite; those entries are never used or credited
        tmask = tmask.clone()
        tmask[..., 0] |= ~tmask.any(-1)
        return masked_categorical(logits, tmask)

    def _farm_gate_masks(self, masks):
        R = masks["sell_upper"].shape[0]
        d = masks["sell_upper"].device
        mk = lambda n, act_ok: torch.stack(
            [torch.ones(R, n, dtype=torch.bool, device=d), act_ok], -1)
        t = lambda n: torch.ones(R, n, dtype=torch.bool, device=d)
        return {
            "sell": mk(NP, masks["sell_upper"] > 0),
            "buy": mk(len(_BUY_IDX), t(len(_BUY_IDX))),
            "seed": mk(NC, t(NC)),
            "animal": mk(NA, t(NA)),
        }

    # ------------------------------------------------------------ collect

    def _infer_act(self, obs, masks, deterministic=False):
        """Full collect path: trunk + ladder sampling + closed-form logp.
        Data-dependent gathers only — no python branches on tensors."""
        tiles_r, us, fs, a_s, hl, val_h = self._streams(obs)
        rows = us.shape[0]
        d = us.device
        unit_active = obs["unit_active"].reshape(rows, U)
        k, smin, smax = self.k, self.smin, self.smax

        # ---- unit ladder ----
        gate_lp = masked_categorical(self.head_gate(us),
                                     self._gate_mask(masks, unit_active))
        gate = categorical_sample(gate_lp, deterministic)         # [R, U]
        verb_lp = masked_categorical(self.head_verb(us), masks["unit_verb"])
        verb = categorical_sample(verb_lp, deterministic)
        us1 = us + self.verb_emb(verb)
        tgt_lp = self._target_logits(us1, tiles_r, verb, masks)
        target = categorical_sample(tgt_lp, deterministic)
        v_t = self.ptr_out(self.ptr_v(self.ptr_tgt_norm(tiles_r))).gather(
            1, target.unsqueeze(-1).expand(-1, -1, us.shape[-1]))
        us2 = us1 + v_t
        us2 = us2 + self.amt_ff(self.amt_norm(us2))
        lo_u, hi_u = spec.unit_amount_bounds(verb, masks)
        amt_p = self.head_amount(us2)
        amount = mix_sample2(amt_p, lo_u, hi_u, k, smin, smax, deterministic)

        # ---- farm gates + amounts ----
        fgm = self._farm_gate_masks(masks)
        bounds = spec.farm_amount_bounds(masks)
        gates, amounts = {}, {}
        farm_params = {
            "sell": (self.head_sell_gate(fs), self.head_sell_amt(fs)),
            "buy": (self.head_buy_gate(fs[:, _BUY_IDX]),
                    self.head_buy_amt(fs[:, _BUY_IDX])),
            "seed": (self.head_seed_gate(fs[:, :NC]),
                     self.head_seed_amt(fs[:, :NC])),
            "animal": (self.head_animal_gate(a_s).view(rows, NA, 2),
                       self.head_animal_amt(a_s).view(rows, NA, 3 * k)),
        }
        lp_sum = torch.zeros(rows, device=d, dtype=torch.float32)
        for h in spec.FARM_HEADS:
            g_logits, a_params = farm_params[h]
            g_lp = masked_categorical(g_logits, fgm[h])
            if h == "animal":
                g_lp = floor_mix(g_lp, fgm[h],
                                 self.explore_floor.get("animal_gate", 0.0))
            gates[h] = categorical_sample(g_lp, deterministic)
            lo, hi = bounds[h]
            amounts[h] = mix_sample2(a_params, lo, hi, k, smin, smax,
                                     deterministic)
            a_lp = mix_logp_at2(a_params, amounts[h], lo, hi, k, smin, smax)
            gsel = g_lp.gather(-1, gates[h].unsqueeze(-1)).squeeze(-1).float()
            lp_sum = lp_sum + gsel.sum(-1) \
                + (a_lp * gates[h].to(a_lp.dtype)).sum(-1)

        hire_lp = masked_categorical(self.head_hire(hl), masks["hire"])
        land_lp = floor_mix(masked_categorical(self.head_land(hl), masks["land"]),
                            masks["land"],
                            self.explore_floor.get("land_stage", 0.0))
        hire = categorical_sample(hire_lp, deterministic).unsqueeze(-1)
        land = categorical_sample(land_lp, deterministic).unsqueeze(-1)

        actions = {
            "unit_gate": gate, "unit_verb": verb,
            "unit_target": target, "unit_amount": amount,
            "sell_gate": gates["sell"], "sell_amount": amounts["sell"],
            "buy_gate": gates["buy"], "buy_amount": amounts["buy"],
            "seed_gate": gates["seed"], "seed_amount": amounts["seed"],
            "animal_gate": gates["animal"], "animal_amount": amounts["animal"],
            "hire": hire, "land_stage": land,
        }
        used = self._used(actions, unit_active)

        # unit logp (used-weighted)
        lp = (gate_lp.gather(-1, gate.unsqueeze(-1)).squeeze(-1).float()
              * used["unit_gate"].float()).sum(-1)
        lp = lp + (verb_lp.gather(-1, verb.unsqueeze(-1)).squeeze(-1).float()
                   * used["unit_verb"].float()).sum(-1)
        lp = lp + (tgt_lp.gather(-1, target.unsqueeze(-1)).squeeze(-1).float()
                   * used["unit_target"].float()).sum(-1)
        amt_lp = mix_logp_at2(amt_p, amount, lo_u, hi_u, k, smin, smax)
        lp = lp + (amt_lp * used["unit_amount"].float()).sum(-1)
        lp = lp + lp_sum
        lp = lp + hire_lp.gather(-1, hire).squeeze(-1).float()
        lp = lp + land_lp.gather(-1, land).squeeze(-1).float()

        value = self.head_value(val_h).reshape(rows)
        m0 = torch.tanh(self.head_margin(val_h).squeeze(-1))
        margin = torch.stack([m0, -m0], 1).reshape(rows)
        return actions, used, lp, value, margin

    @staticmethod
    def _used(actions, unit_active):
        gate_on = (actions["unit_gate"] > 0) & unit_active
        verb = actions["unit_verb"]
        counts = (verb >= spec.V_PICKUP0)          # PICKUP or PLACE
        ones = lambda k: torch.ones(actions[k].shape, dtype=torch.bool,
                                    device=unit_active.device)
        return {
            "unit_gate": unit_active,
            "unit_verb": gate_on,
            "unit_target": gate_on,
            "unit_amount": gate_on & counts,
            "sell_gate": ones("sell_gate"),
            "sell_amount": actions["sell_gate"] > 0,
            "buy_gate": ones("buy_gate"),
            "buy_amount": actions["buy_gate"] > 0,
            "seed_gate": ones("seed_gate"),
            "seed_amount": actions["seed_gate"] > 0,
            "animal_gate": ones("animal_gate"),
            "animal_amount": actions["animal_gate"] > 0,
            "hire": ones("hire"),
            "land_stage": ones("land_stage"),
        }

    # ------------------------------------------------------------- update

    def _distributions(self, obs, masks, actions):
        """Update path: full grids for every head, streams teacher-forced on
        the STORED verb/target (the same conditioning act() sampled under)."""
        tiles_r, us, fs, a_s, hl, val_h = self._streams(obs)
        rows = us.shape[0]
        unit_active = obs["unit_active"].reshape(rows, U)
        k, smin, smax = self.k, self.smin, self.smax
        verb = actions["unit_verb"].long()
        target = actions["unit_target"].long()

        logp = {
            "unit_gate": masked_categorical(
                self.head_gate(us), self._gate_mask(masks, unit_active)),
            "unit_verb": masked_categorical(self.head_verb(us),
                                            masks["unit_verb"]),
        }
        us1 = us + self.verb_emb(verb)
        logp["unit_target"] = self._target_logits(us1, tiles_r, verb, masks)
        v_t = self.ptr_out(self.ptr_v(self.ptr_tgt_norm(tiles_r))).gather(
            1, target.unsqueeze(-1).expand(-1, -1, us.shape[-1]))
        us2 = us1 + v_t
        us2 = us2 + self.amt_ff(self.amt_norm(us2))
        lo_u, hi_u = spec.unit_amount_bounds(verb, masks)
        amt_p = self.head_amount(us2)
        if self.sampled:
            logp["unit_amount"] = mix_pack(amt_p, actions["unit_amount"].long(),
                                           lo_u, hi_u, k, smin, smax)
        else:
            logp["unit_amount"] = mix_grid2(amt_p, lo_u, hi_u,
                                            k, smin, smax, spec.AMT_MAX)

        fgm = self._farm_gate_masks(masks)
        bounds = spec.farm_amount_bounds(masks)
        farm_params = {
            "sell": (self.head_sell_gate(fs), self.head_sell_amt(fs)),
            "buy": (self.head_buy_gate(fs[:, _BUY_IDX]),
                    self.head_buy_amt(fs[:, _BUY_IDX])),
            "seed": (self.head_seed_gate(fs[:, :NC]),
                     self.head_seed_amt(fs[:, :NC])),
            "animal": (self.head_animal_gate(a_s).view(rows, NA, 2),
                       self.head_animal_amt(a_s).view(rows, NA, 3 * k)),
        }
        grid_max = {"sell": spec.AMT_MAX, "buy": spec.AMT_MAX,
                    "seed": spec.SEED_AMT_MAX, "animal": spec.AMT_MAX}
        for h in spec.FARM_HEADS:
            g_logits, a_params = farm_params[h]
            logp[f"{h}_gate"] = masked_categorical(g_logits, fgm[h])
            if h == "animal":
                logp[f"{h}_gate"] = floor_mix(
                    logp[f"{h}_gate"], fgm[h],
                    self.explore_floor.get("animal_gate", 0.0))
            lo, hi = bounds[h]
            if self.sampled:
                logp[f"{h}_amount"] = mix_pack(
                    a_params, actions[f"{h}_amount"].long(), lo, hi,
                    k, smin, smax)
            else:
                logp[f"{h}_amount"] = mix_grid2(a_params, lo, hi, k, smin,
                                                smax, grid_max[h])
        logp["hire"] = masked_categorical(self.head_hire(hl),
                                          masks["hire"]).unsqueeze(1)
        logp["land_stage"] = floor_mix(
            masked_categorical(self.head_land(hl), masks["land"]),
            masks["land"],
            self.explore_floor.get("land_stage", 0.0)).unsqueeze(1)

        value = self.head_value(val_h).reshape(rows)
        m0 = torch.tanh(self.head_margin(val_h).squeeze(-1))
        margin = torch.stack([m0, -m0], 1).reshape(rows)
        return logp, value, margin

    # ------------------------------------------------------------- public

    def act(self, obs, masks, deterministic=False):
        fn = self._dist_infer if self._dist_infer is not None else self._infer_act
        actions, used, lp, value, margin = fn(obs, masks, deterministic)
        rows = lp.shape[0]
        unit_tile = obs["unit_tile"].reshape(rows, U)
        actions = dict(actions)
        actions.update(spec.translate_actions(actions, unit_tile))
        return PolicyOutput(actions=actions, logp=lp,
                            entropy=torch.zeros_like(lp),
                            value=value, aux_margin=margin, used=used)

    def forward(self, obs, masks, actions, used):
        return self.evaluate_actions(obs, masks, actions, used)

    def evaluate_actions(self, obs, masks, actions, used):
        logp, value, margin = self._distributions(obs, masks, actions)
        total_lp, total_ent = joint_logp_entropy2(logp, actions, used,
                                                  sampled=self.sampled)
        return total_lp, total_ent, value, margin, logp

    def compute_value(self, obs, masks):
        with torch.no_grad():
            _, _, _, _, _, val_h = self._streams(obs)
            rows = 2 * obs["tiles"].shape[0]
            return self.head_value(val_h).reshape(rows)

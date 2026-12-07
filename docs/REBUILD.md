# v2 rebuild — the OWL-ladder architecture (net2/spec2)

Status: implemented 2026-08-23, pre-first-training-run. Old stack (spec.py /
model.py / joint.py) untouched and still the deploy/submission path until v2
has trained weights.

Design settled in conversation against the OWL source
(github.com/IsaiahPressman/kaggle-orbit-wars, `python/owl/model/
stateless_transformer_v1.py` + `model/actor/discrete_targets.py`) and the
author's writeup. No backward compatibility: new action space, new heads,
new checkpoints.

## Action space

**No movement vocabulary.** Every unit action is verb + target tile
("intention"): standing on the target executes the verb, otherwise the
grounding emits one greedy step toward it (exactly what GOTO did; the old
random-walk failure — 3.8 animals bought/game, zero ever transported — is
why raw moves stay dead). 39 verbs = DROP WATER HARVEST FERTILIZE DIG
BUILD_COOP BUILD_PASTURE FEED COLLECT_FERTILIZER CARE + PLANT×5 + PICKUP×12
+ PLACE×12. Verb v executes as old op v+5, so `translate_actions()` lowers
v2 actions onto the primitive engine untouched (TorchVecEnv, CUDA graphs,
official-engine grounding all reuse the old op space).

**Unit ladder** (per unit, one trunk pass, sequential conditioning):
1. gate — act or pass (Bernoulli-equivalent 2-way; act legal iff any
   (verb, tile) legal)
2. verb — 39-way masked; sampled verb's embedding added into the stream
3. target — pointer Q(stream)·K(tile token)/√d over the 100 own-farm tile
   tokens, masked by the sampled verb's tile-legality row; the SELECTED
   tile's V (output-projected) is added into the stream, then a small FF
   block refines it (OWL DiscreteTargetsActor, verbatim pattern)
4. amount — discretized logistic mixture (k=8) truncated to the TRUE
   bound: [1, shed stock] for PICKUP, [1, carried] for PLACE. The gate owns
   zero; committed amounts are ≥1 (OWL's `[3, num_ships]` pattern).

**Farm level**: per entity gate → amount[1, upper]. sell×9 (reader tokens,
gate legal iff stock>0, amount ≤ stock), buy×2, seed×5, animal×3 (shed
stream, per-species groups). hire (0–10) and land (0–3) stay categoricals —
their 0 option is the gate. No money-gating anywhere: sells execute first,
revenue may fund, engine clamps. v2 seed cap = 200 (old stack's 1000 was
5x past anything a bankroll executes; audits show bulk orders in the tens;
spec2.SEED_MAX, old spec.SEED_MAX untouched).

**Legality is factored**: `tile_verb [R,39,100]` (tile+player facts, "as if
standing there" — position never enters) × `unit_verb [R,U,39]` (carry
conditions). Target mask = gather tile_verb at the sampled verb. Staleness
(world moves before arrival) is accepted: the verb no-ops on arrival and the
wasted turn is the feedback.

## Tokens / trunk

Board at grid 10 — 200 per-tile tokens (per-tile stems, conv path deleted),
T = 273. Same leakage mask invariant as joint.py (public↔public, private→
public+own, V reads all, none read V). Heads are token-only reads plus one
concat: unit/farm streams = MLP([entity, gpub, shed, plan]) — OWL
concatenated entity+player-summary+plan before its actor MLPs; gpub+shed
stand in for their per-player summary token. Critic: linear 2-out on the
value token (dense rewards), tanh margin aux. Trunk shape (depth/width/
heads) is a config knob, not architecture; OWL reference: 38 blocks × 16
heads × d384.

## Init lessons carried over (paid for in GPU-hours)

- fp32 mixture math everywhere (bf16 tail cancellation: collect/update logp
  disagreed by tens of nats, kl 5e14 under compile)
- zero-init every head's output layer + the pointer query (uniform-over-
  legal start) + the V out-projection (amount stream independent of random
  tile embeddings at init)
- spending gates start stingy (buy/seed/animal −3.0, land[1:] −2.5,
  hire[1:] −4.0) — the turn-2-bankruptcy → 0-0-ties → no-signal lesson;
  unit gate starts pro-act (+2.0)
- anchored mixture means on [lo, hi], zero-heavy budget machinery deleted
  (the real gate replaced it)

## Wiring

- `spec2.py`: verbs, masks (`compute_masks2_t`), bounds, `translate_actions`
- `net2.py`: KfarmNet2 (`arch: "v2"`, `mixture_k`), teacher_kl2, HEAD_ORDER
- torch_env `obs_mode="v2"`; ppo.py: net class/buffer specs/teacher heads
  all keyed off `arch: v2`; buffer stores v2-native actions, env consumes
  the translated primitive keys merged into the same dict
- tests/test_net2.py: mixture bounds, translation, masks, env loop,
  collect==update logp, bitwise no-leakage

## board_grid variants (2026-08-24)

Measured on H100, d128: grid 10 = 20.7k sps (collect 14.6s / update 36.0s
per 1M-step update). The update grids + T=273 trunk dominate. KfarmNet2 now
takes `board_grid`:
- **10**: per-tile trunk tokens; pointer K/V = trunk hiddens (contextual
  keys). The reference design.
- **5**: conv-pooled board context (T=123, ~2.5x trunk) with the STEM-KEY
  pointer — K/V from raw per-tile stems + position, outside the trunk.
  Content-aware, context-free keys; the query carries all context. Ladder,
  masks, actions identical.
Running configs MUST pin board_grid explicitly (ModelConfig default is 5,
a legacy of the old arch — an unpinned v2 config would silently rebuild at
grid 5 on resume against grid-10 checkpoints).

Live A/B arms (all seed 127, same F1 recipe): expV2_pilot (H100, grid 10,
graphs off — learning baseline), expV2_graphs (h200 3g MIG, grid 10,
graphs on — statistical twin of pilot through early its, validates graphed
ladder RNG), expV2_g5 (same MIG silicon, grid 5 + graphs — sps and
pointer-quality comparison vs expV2_graphs).

## Init v2 (2026-08-24) — the day-1 bankruptcy diagnosis

Measured with 256-env init probes (fresh net, no training):
- Original v2 init (v1-carryover): committed purchase amounts averaged
  MID-RANGE (seed commits of exactly 100 packets = midpoint of [1,200]) —
  broke by day 1 (3000 -> 7 coins). Cause: v1's protection was zero-heavy
  component WEIGHTS + small means, and the v2 port replaced the weights
  with gates but kept the even-spread anchors on the conditional amounts.
- Downstream: the policy's cheapest escape from the bleed is closing the
  spending gates (one logit each) -> the g5 entropy collapse (ent 3.0 at
  update 85, land gate shut, quads 2->1, animals never sampled), fossilized
  by the first teacher promotion at update 50 (tkl 0.5).
- CRITICAL BASELINE: the old arch's budget init was ALSO broke (money
  mean=1 after day 1, same land overbuy, planted 0.29 tiles). Every run
  ever trained started day-1-bankrupt and dug out. Survivability is not
  the bar; reducing the close-the-gates gradient pressure is.
- Fix (net2.py): init_mixture_log_ — log-spaced small anchors + DESCENDING
  component weights on buy/seed/animal amounts (committed means ~2-3);
  per-head spend budget vs the 3000 bankroll (seeds ~25/turn, animals
  gate -4, land -5: the residual bankrupter was land at v1's -2.5 = ~20%
  open/turn = both quadrants bought day 1). Even anchors stay on sell +
  unit amounts (selling most of stock is legitimate).
- Result: day-1 money 300 vs v1's 1; drain rate halved; exploration rates
  per category explicitly budgeted (an animal every ~2 days, land every
  ~2 days, per env).
- expV2b (stud-3, 2x rtx6000 DDP, venv-bw) = fixed init + mixture_k 4 +
  grid 5 + graphs. expV2_g5 continues on the OLD init as the control.

## The mix_grid2 miscompilation (2026-08-24, nan_hunt job 1753160)

torch.compile (inductor) miscompiles mix_grid2 — the two-sided
boundary-collapsed grid enumeration. Standalone: compiled output wrong by
8.97e-2 nats vs eager, IDENTICAL in fp32 and bf16 (broken codegen, not
precision). Fused into _distributions it degrades to NaN at the mix_grid2
call sites (amount grids only, never gates/verb/target). Reproduced on
H100 + torch 2.11 AND on torch 2.5.1 with the mixture_k=4 graph
(expV2ref_nan1); k=8 graphs happened to dodge the bad lowering — meaning
earlier full-compile runs may have carried silently-wrong grid logps.
Fix: @torch.compiler.disable pinned on mix_grid2 permanently — probability
math never meets the compiler (same philosophy as the fp32 forcing).
Validated: full-compile-with-eager-grid = CLEAN (hunt variant B), tests
green. compile_scope "trunk" remains as a belt-and-braces config option;
expV2b moved back to "full" + graphs off pending a 2.11 reduce-overhead
check; expV2ref (torch 2.5.1) runs full + graphs.

## Sampled amount statistics (2026-08-24, amount_stats config)

`amount_stats: sampled` removes ALL grid enumeration from the training
path: PPO ratio logp = closed-form mix_logp_at2; entropy = stratified
Q=8 quantile estimate at own points (OWL entropy_ship_quantiles);
teacher KL = (1/Q) sum [log t - log s] at the TEACHER's stratified points,
both closed-form (net2.mix_points / mix_entropy_est / mix_pack;
teacher_kl2 sampled branch). The mix_pack ([...,3k+4]: lp | ent | params |
lo | hi) replaces 101-1001-cell grids — update + teacher prepass lose
their dominant cost, the teacher cache shrinks ~25x, and mix_grid2 leaves
the training path entirely (it remains as the exact reference for tests).
Validated: estimator tests (self-KL exactly 0, KL corr >0.9 vs exact,
entropy within 0.1 in mean), sampled-mode logp == collect logp, full PPO
smoke with active teacher matching exact-mode trajectories to 3 decimals.
Default "exact" — running experiments unchanged; enable in the next run
generation.

## Open review items

1. **Sampling order — RESOLVED in our favor.** OWL implemented three
   launch_mode variants: `binary` (gate -> target -> size; rationale in
   their docs/model-architecture.md: "No-launch rows skip ship-support
   enumeration entirely"), `binary_after` (target -> size -> gate, gate
   projected from the target-conditioned stream, target trained on
   no-launch rows too), and `target_token` (gate folded into a phantom
   target slot). Their SHIPPED default (configs/model/actor/
   discrete_targets.yaml) is `binary` — the same gate-first order we use.
   `binary_after` remains a known alternative if verb/target learning ever
   looks starved on pass-heavy units; no recorded evidence it was better.
   (Their actor config also shows n_action_mixtures: 4 vs the writeup's 8;
   ours is the mixture_k knob, default 8.)
2. **Deploy** (kaggle_agent) not yet ported: needs a CPU translate step in
   front of the old `spec.ground_actions`. Blocked on having v2 weights
   worth deploying.
3. Entropy coefficient is uniform across heads; gate vs verb vs amount
   entropy weighting is a future knob.
4. Per-player summary token (regrouping gpub's mixed-seat scalars) is pure
   input plumbing if seat-symmetry ever looks off.

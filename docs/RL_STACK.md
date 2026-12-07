# RL stack — decision log

Every reviewable decision in the v1 stack, with rationale and, where
applicable, the Orbit Wars (OWL = IsaiahPressman/kaggle-orbit-wars, 1st place)
reference it borrows from. Code: `kfarm/rl/`.

## 1. Observation representation (`spec.py`)

| Decision | Choice | Rationale |
| --- | --- | --- |
| Structure | entity tokens: 100 own tiles + 100 opp tiles + 9 products + 9 unit slots + global (+ learned plan & value tokens) = 221 | matches game structure (grid + market + units); enables per-entity heads. OWL pattern. |
| Opp farm at full resolution | yes (100 tokens) | opponent's planting pipeline predicts future market gluts — core strategic signal |
| Products as tokens | yes, with price/inventory/stock/demand features | market is the game; sell/buy heads read off these tokens |
| Engineered features | town demand rate per product; post-dump marginal price | OWL lesson (Isaiah: forward-sim features "would have been a more efficient use of GPU" — provide them upfront) |
| Normalizations | money log1p/log1p(5000); days /30; counts /caps | keep inputs O(1); documented inline |
| Seat flag in globals | yes (`g[18]`) | player 0 has a microscopic engine priority edge (HIRE/BUY_LAND and market commits resolve player-0-first at equal order index); the net may learn it |
| Hidden info | opponent `private` (shed/seeds/inventories) NOT encoded | it is not available at deployment; see §5 |

## 2. Action representation (`spec.py`)

| Decision | Choice | Rationale |
| --- | --- | --- |
| Factored constant-size heads, independent sampling | unit_op (20×44), count heads below, hire (11), land (4) | OWL evidence: per-entity heads + trunk attention beat autoregressive decoding; ≤20 units doesn't need AR |
| ALL quantities exact | **truncated discretized logistic mixture** over exact counts, K=3, exact enumeration on the 0..100 grid — unit_qty (per unit), sell (per product, truncated at stock), buy, buy_seed, buy_animal | user decision: "I want exact n, no eyeballing buckets." OWL 1st place metered exact ship counts the same way. 100 is structural (shed cap bounds every transfer), not tuned. Enumerable support makes logp/entropy/KL exact |
| No money-based truncation/masks | buy grids full 0..100; hire/land masks structural only (hands ≤19, quads ≤4) | sells execute FIRST in the queue, so same-turn revenue may fund purchases — pre-turn money gates would forbid the sell-and-reinvest play; engine no-ops what stays unaffordable |
| Hire/land | exact categoricals 0..10 / 0..3 (engine per-turn maxima: order cap, 3 quadrants) | tiny support; mixture would be ceremony |
| Legality masks | exact, mirrored from engine guards | collapses effective branching; test-enforced: every mask-legal op verified state-changing (6,978 cases) |
| Grounding | sells revenue-desc capped at 10−n_strategic, then land → hires → animals → seeds → buys (strategic slots guaranteed); PLANT deconfliction (engine's atomic-cancel rule would nuke all) | deterministic, testable; old sells-first truncation silently dropped every hire/land on full-shed turns |

## 3. Model (`model.py`)

| Decision | Choice | Rationale |
| --- | --- | --- |
| Trunk | pre-norm transformer, GELU FF ×4, no dropout, d=128 depth=4 heads=8 (~1.2M params) | OWL baseline config; small models proved competitive (13th place: 1.2M) |
| Init | orthogonal, zero bias; residual out-projections ×1/√(2·depth) (applied **after** orthogonal init); policy head final layers zeroed (near-uniform start) | OWL conventions; zeroed heads give maximum-entropy start under masks |
| Embeddings | tile pos table (100, shared self/opp) + side emb; product-id; unit-slot; token-type; unit tokens also add their tile's pos-emb | ties units to tiles through attention geometry |
| Plan token | 1 learned token; every action head input = concat(entity_h, global_h, plan_h) | OWL's one hand-designed exception — coordination scratchpad for independently-sampled heads |
| Critic | value read from dedicated value token (+global); auxiliary margin head tanh((m₀−m₁)/2000) | OWL value tokens; aux head gives dense representation signal under sparse win reward |
| LayerNorm everywhere | yes | Isaiah: LayerNorms (vs his old unnormalized CNNs) largely ended training collapse |

## 4. PPO (`ppo.py`, defaults in `config.py`)

| Decision | Choice | OWL default | Notes |
| --- | --- | --- | --- |
| reward_mode | `win` (+1/−1/0 terminal only), gamma=1.0 | same | `margin` (tanh margin) and `money_dense` (Δmoney/1000) config-selectable for bring-up experiments |
| horizon | 64, envs persist, critic bootstraps | same | 719-turn episodes never fit a rollout; standard truncated GAE |
| GAE λ | 0.95 | same | |
| epochs / clip / vf_clip / vf_coef / grad_norm / target_kl | 1 / 0.2 / 0.2 / 0.5 / 0.5 / 0.03 | same | loss formulas line-follow OWL `_ppo_loss_components` |
| ent_coef | 1e-3 | 1e-6 | deviation: tiny models + masked actions need more exploration pressure; revisit downward as models grow |
| advantage normalization | off (config) | off | |
| LR | 3e-4, linear warmup (20); `lr_schedule: cosine` decays to a **floor** of `lr_min_ratio`·lr (10% — never to 0), `flat` holds lr constant after warmup | warmup+cosine | user request: flat option + non-zero floor. Isaiah: LR is the knob; expect manual warm restarts |
| Teacher | KL to last-best checkpoint, coef 1e-3, active after first promotion | same (`teacher_mode=last_best`) | |
| Promotion | eval vs last-best every 50 updates, 16 games, seats alternated, stochastic; promote at ≥70% | 70% gate | THE metric per Isaiah |
| Joint logp | sum over used heads only (qty head counted only when its op was PICKUP/PLACE); act/evaluate consistency test-enforced | conditional-head bookkeeping as in SC2-style nets | |
| aux margin loss | MSE, coef 0.25, only on steps whose episode terminal landed in the buffer | — | discardable at inference |

## 5. Self-play & information (mid-build review decisions)

- **Both seats, one batched forward, shared parameters**: vec env rows =
  2·n_envs (seat-major); every seat of every game goes through the same net in
  one `act()` call and into the buffer. This is the both-sides-data benefit.
- **No OWL-style joint single-sequence actor**: Orbit Wars is fully
  observable, so one sequence emitting all players' actions leaks nothing.
  Kaggriculture hides `private` — a joint actor would train on information
  absent at deployment. Attention-masking inside one sequence doesn't fix it
  (leakage routes through shared tokens across layers). Also O(n²) attention
  makes one 440-token joint pass ≈ 2× the cost of two batched 221-token rows.
- **Centralized critic (MAPPO-style)**: legal (value head is train-only) but
  requires a separate critic net — shared trunk would leak into policy heads.
  Deferred; revisit if critic explained-variance stalls.

## 5b. Torch-vectorized environment (2026-08-14)

The env was rewritten as batched tensor ops (`kfarm/rl/torch_env.py` +
`torch_obs.py`), GPU- or CPU-resident — obs encoding and H2D transfer cease to
exist as costs; grounding/masks/rewards all in-tensor. Review-relevant points:

- **Custom CUDA rejected** (branchy SIMT-hostile logic; forward is the real
  ceiling); **Rust shelved** (torch-vec wins under multi-GPU: per-rank
  on-device env shards, no shared-CPU contention).
- **Parity strategy**: weeds/shop draws are exogenous inputs (torch RNG in
  training; in tests replayed from the bit-exact Python reference engine via
  its new `event_log`). `scripts/parity_torch_env.py` compares complete state
  dicts every turn + obs/masks tensors; local: seeds 3/5/11 × full 718-turn
  episodes exact. Documented deviations: synchronized env clock; fixed item
  order in DROP/EOD dump (observable only under shed overflow; sweeps run at
  shedCapacity 10k + targeted overflow tests).
- **Bugs the parity harness caught**: scatter-collision zeroing the market
  queue; engine-atomic vs grounding-sequential PLANT semantics; and a
  view-aliasing bug (`sell_upper` aliased `env.shed`, mutated by step()) that
  silently produced 1e8-scale PPO ratios — the strongest argument yet for
  trajectory-exact parity tests.
- **Trainer**: teacher pre-pass (last-best logp grids cached once per rollout,
  chunked bf16), bf16 autocast update, TF32, fused Adam, optional compile,
  DDP via torchrun (per-rank env shards + seeds, find_unused_parameters for
  conditionally-used heads, rank-0 eval/promotion broadcast).
- `normalize_advantages` default flipped to True (deviation from OWL):
  sparse-reward cold start at small batch collapsed entropy without it.

## 5c. Env optimization round 2 (2026-08-15)

All variants parity-exact (full 719-turn episodes, loop / fast / static /
static+compiled). Measured on RTX PRO 6000 Blackwell (stud-3), torch 2.11:

| N | workload | loop | fast | +compile unit | +compile obs |
| --- | --- | --- | --- | --- | --- |
| 1024 | starter | 42.1ms | 41.9ms | 23.8ms | **21.3ms (1.98x)** |
| 1024 | dump | 49.9ms | 46.1ms | 27.5ms | **25.4ms (1.97x)** |
| 4096 | starter | 42.7ms | 42.7ms | 43.6ms | (neutral) |

- **Market phase**: per-turn host syncs (`while .any()`) removed — a 2-sync
  dispatcher precomputes max order size, then each index runs either a
  bounded lockstep or a closed form (per-product price tables + prefix sums;
  stride-2 prefixes for the SELL+SELL interleave, batched `searchsorted` for
  money-aborted buys). Worth ~8% on dump-heavy traffic, ~0 on light: the
  *sync removal* was the real fix, closed form is insurance.
- **compile_unit + compile_obs**: ~2x below 2048 envs (launch-bound), neutral
  above (bandwidth-bound) -> `EnvConfig.compile_env_max_envs=2048` gates it.
  Required moving the clock (`day/hour/step/town gates`) into device tensors
  so Dynamo doesn't specialize per in-game hour.
- **static buffers**: preallocated obs/mask, written in place. Forced a
  trainer fix — obs must be snapshotted *before* `env.step()`
  (`write_obs`/`write_rew` split); the old ordering would have recorded
  post-step observations, the same aliasing class as the `sell_upper` bug.
- **Whole-step CUDA graph: implemented but NOT adopted.** `market_mode=
  "static"` (fixed schedule, tensor-gated town/decay, zero syncs) is
  parity-exact and capturable in principle, but (a) capture fails when the
  step contains compiled regions ("Offset increment outside graph capture"),
  and (b) eager static is ~8x slower than `fast` because every index pays
  both the 16-round lockstep and the closed form. Kept behind flags for
  future work; **the recommended config is `market_mode="fast"` +
  compile_unit + compile_obs**.

Env at N=4096 supplies ~192k agent-transitions/s against a model that
consumes ~15k obs/s — the environment is now <10% of collection and no
longer the thing to optimize.

## 5d. End-to-end training throughput (2026-08-15, RTX PRO 6000, torch 2.11)

Single GPU, joint arch, horizon 32, minibatch 4096, bf16, env optimizations on.
`compile: true` is now the default (`compile_available()` probes at startup and
falls back to eager — torch.compile raises at first *call*, not at wrap time,
so a try/except around the wrap is not sufficient).

| model | N | collect SPS | update SPS | total (eager) | total (compiled) |
| --- | --- | --- | --- | --- | --- |
| 1.2M | 1024 | 25.1k | 43.9k | 13.8k | **15.9k** |
| 1.2M | 2048 | 34.1k | 43.9k | 16.3k | **19.2k** |
| 1.2M | 4096 | 53.7k | 43.9k | 20.0k | **24.2k** |
| 22M | 1024 | 13.8k | 7.8k | 4.2k | **5.0k** |
| 22M | 2048 | 15.1k | 7.7k | 4.4k | **5.1k** |

Model-size scaling, compiled, one GPU (MIG 3g @N=4096 for <=22M; Blackwell
@N=2048 mb512 for 50M/100M — larger models need smaller minibatches, 22M
OOMs at mb 4096 on 71GB):

| model | params | update SPS | total SPS | vs 1.2M | int8 size |
| --- | --- | --- | --- | --- | --- |
| 1.2M | 1.3M | 37.9k | **19.2k** | 1.00x | 1 MB |
| 5M | 6.8M | 17.6k | **10.9k** | 0.57x | 7 MB |
| 22M | 22.3M | 7.5k | **5.2k** | 0.27x | 22 MB |
| 50M | 61.7M | 3.8k | **2.8k** | 0.14x | 62 MB |
| 100M | 117.2M | 2.2k | **1.6k** | 0.09x | **117 MB (over cap)** |

90x the parameters costs only 12x the throughput, but the curve steepens:
below ~20M we pay dispatch latency (capacity nearly free), above it we pay
FLOPs (22M->62M: 2.8x params for 1.9x cost; 62M->117M: 1.9x for 1.7x).
Update SPS is flat in N at every size; collect scales with N, so big models
want big N to stay collect-fed (100M gains nothing from N=1024->2048).

**Kaggle's 100MB submission cap** binds above ~50M even at int8 (fp32 is 4x
these figures). Train in bf16 and quantize post-hoc; QAT only if measured
PTQ degradation shows up in head-to-head eval. 22M is the recommended
target: 22MB int8, 5.2k SPS, 17x the capacity we have evidence of needing.

Hardware comparison (1.2M, N=2048, compiled, same torch 2.11 stack):

| GPU | total SPS | notes |
| --- | --- | --- |
| RTX PRO 6000 Blackwell (stud-3) | **19.2k** | fastest; `short-temporary` |
| H200 MIG 4g.71gb (hopper-2) | 15.9k | 83% of full Blackwell |
| H200 MIG 3g.71gb (hopper-2) | 15.4k | 80%; 3g vs 4g differ by only ~3% |
| A100-40GB (dgx) | ~9.7k | prior measurement |

**MIG slices are the best capacity/contention trade on this cluster**: ~80% of
Blackwell throughput on the partition that is most often idle, and 3g is
within 3% of 4g (our workload is launch/bandwidth-bound, not SM-bound), so
prefer `gpu:h200_3g.71gb` and leave 4g slices for others. Scouting runs
belong here; reserve whole cards for production runs.

- compile is a flat **+15-21%** everywhere (update 34k -> 44k at 1.2M).
- 1.2M is collect-bound below N=4096 and update-bound above; 22M is
  update-bound everywhere (update is ~2/3 of wall time).
- Blackwell vs A100 at 1.2M: 24.2k vs 9.7k SPS single-GPU (~2.5x).
- **Gumbel-max sampling** replaced `torch.multinomial` in the action heads:
  identical distribution (verified 0.0024 max error over 200k draws, masked
  classes never drawn), 0.18ms vs 0.60ms per call, 6 calls per collect
  forward.
- Considered and rejected: trimming the sell-grid to the batch max stock —
  the teacher pre-pass preallocates its cache from the first chunk's shape,
  so per-chunk grid sizes would crash it; payoff was a few percent.

## 6. Known limitations / next steps

0. **Current numbers (2026-08-14, end of perf rounds, torch 2.5.1+cu121)**:
   with bf16-collect + CUDA-graphed act (`collect_graphs`): **1.2M model:
   9.7k SPS per A100 (~37k projected on 4×, ~3.2B steps/day). 22M model
   (d384×10, `configs/a100_20m.yaml`): 2.25k SPS per A100 (~9k on 4×,
   ~0.8B steps/day)** — only 4.3× slower than 1.2M despite 16× FLOPs (the
   1.2M model runs the GPU at ~3% utilization; scale is cheap here).
   State-space reduction evaluated and rejected: at d≥384, sequence-dependent
   attention is ~9% of layer FLOPs — pooling opponent tiles would save
   single digits and lose the market-glut early-warning signal.
   Earlier milestones: 4×A100 DDP 29k SPS (pre-bf16-collect); 1×A100 7.4k.
   Perf findings log:
   - torchrun elastic rendezvous segfaults on Eden (IPv6 errno-97 in c10d
     `_call_store`); srun absent on compute nodes → **manual rank-fork with
     MASTER_ADDR=127.0.0.1 is the launch path** (`cluster/ddp5_job.sh`).
   - nn.MultiheadAttention's native fast path materializes [B,H,T,T] (23.9GB
     at mb=16384) → replaced with explicit QKV + F.scaled_dot_product_attention
     (flash; +8% e2e at mb=4096).
   - mb≥8192 still OOMs on 40GB from plain activation memory; activation
     checkpointing would unlock it but isn't worth it at 1.2M params. mb=4096.
   - torch 2.3.1 had no py3.12 Dynamo and its silent-no-op "upgrade" cost a
     round: pin `torch==2.5.1+cu121` with dual-index resolution.
   - DDP unused-param traps: qty head (zero-grad anchor over all head grids)
     and the aux margin head in terminal-free minibatches (`(margin*0).sum()`
     instead of a detached zero).
   - Zero-init value/margin heads: with terminal-only rewards a random critic
     made early advantages pure noise. Early "entropy collapse" 12→2 is
     benign mask contraction (uniform policy spends to broke), not collapse.
   Historical (python-env baseline, 2026-08-13):
1. **Throughput** (measured 2026-08-13, 1×A100-SXM4-40GB on Eden dgx-2,
   torch 2.3.1+cu121, d128×4 model, n_envs=32):
   engine 27.9k turns/s/core · encode+masks 2,576 obs/s (0.39 ms) · forward
   6.9k/13.0k/15.8k obs/s at B=64/256/1024 · collect 1,386 SPS serial /
   2,273 SPS with 16 workers · update 0.4–0.5 s per 2,048 transitions
   (~4.3k SPS-eq). **Bottleneck = Python obs encoding** (~53% of serial
   collect; GPU ~15% utilized). Worker scaling is poor (1.6× at 16×) due to
   per-turn IPC + centralized forward. Fix = Rust encoder (ENV_REWRITE.md
   stage 2); trainer consumes batched arrays already, so the swap is contained
   in `vec_env.py`.
2. **Env phase correlation**: all envs start at turn 0 together (fixed
   719-turn episodes → synchronized dones). Acceptable for v1; de-phasing
   (random-length burn-in discard) is a small collector change if batch
   diversity proves poor.
3. **Opponent pool**: only last-best-as-teacher-KL today; playing a fraction
   of envs against frozen past checkpoints is scaffolded in the design but not
   wired (config would gate rows out of the training batch).
4. **UPGO**: another OW gold reported large gains; candidate advantage-mode
   config after the pipeline is proven.
5. **Submission path**: `eval_match.py` shows single-obs inference; the actual
   Kaggle `main.py` (weights bundling, remainingOverageTime fallback routing,
   possible numpy-only inference) is unbuilt.

## Verified (tests/test_rl_stack.py — all green)

logistic head normalization/truncation/entropy · grounding cap/order/
deconfliction · mask soundness (6,978 legal ops state-changing) · act vs
evaluate_actions logp/entropy/value consistency · sampled actions respect
masks · 3-update smoke train with finite losses · checkpoint save/load
roundtrip · 5-update CUDA run at baseline scale (1.23M params).

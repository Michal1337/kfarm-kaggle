# Kaggriculture environment rewrite — proposal & status

> **SUPERSEDED (2026-08-14, user decision):** the stage-2 rewrite was built as
> a **torch-vectorized env** (`kfarm/rl/torch_env.py`) instead of Rust — it
> wins under multi-GPU DDP (per-rank on-device env shards, zero H2D, no shared
> CPU pool) and needs no extra toolchain; custom CUDA was rejected (branchy
> SIMT-hostile step; model forward is the true ceiling). Parity: 16 seeds ×
> full episodes exact vs the stage-1 reference (exogenous weed/shop events
> replayed from its `event_log`). The Rust plan below is kept as the fallback
> design document. Current numbers live in docs/RL_STACK.md §5b/§6.

Goal: maximum simulation throughput (SPS is king) for PPO self-play training on
the Eden cluster, with **provable parity** against the
official engine at every stage. No training jobs launched yet; this doc is the
plan of record for the env side.

## Why a rewrite

The official `kaggle-environments` framework is the bottleneck, not the game:
per-step deepcopies, JSON schema validation, and agent sandboxing dominate.
The game logic itself (~900 lines of dict manipulation) is cheap.

Measured on the dev machine (single core, Python 3.12):

| engine | agents | ms/episode | turns/s | agent-SPS |
| --- | --- | --- | --- | --- |
| official framework | starter vs starter | 3,464 | 208 | 415 |
| **kfarm.engine (stage 1)** | starter vs starter | **66** | **10,949** | **21,899** |
| kfarm.engine (stage 1) | exerciser vs exerciser (market-heavy) | 203 | 3,549 | 7,099 |

Stage 1 alone is a **53×** speedup. One 48-CPU node (`sr-*` / dgx CPU
allocation) extrapolates to ~0.5–1M agent-SPS for scripted rollouts — already
enough for CMA-ES/scripted-bot work and early RL bring-up. The Rust stage
targets another 10–50× plus, critically, **in-core observation encoding**,
which is what actually dominates a real RL collection loop.

## Stage 1 — framework-free Python reference engine (DONE)

`kfarm/engine.py`: line-faithful port of the official
`kaggriculture.py` (1.32.6) with the framework stripped. Same state layout,
same mutation order, same RNG stream (`Random((seed*1_000_003) ^ day)`,
player-0 weeds → player-1 weeds → shop draw).

**Parity guarantee**: `scripts/parity_check.py` runs the official env with
deterministic agents, replays the recorded actions through `kfarm.Engine`, and
diffs the *complete* state (farms, tiles, market inventory+prices, town,
both privates, day/hour) after every one of the 719 turns, plus final rewards.
Current suite: {starter², exerciser², starter-vs-exerciser} × seeds {11, 42} —
all bit-exact. `exerciser_agent` is a deterministic chaos agent covering every
op, every market order type, hires, land buys, animals, and malformed inputs.

Run it after **any** `kaggle-environments` upgrade (engine drift = silent
strategy bug):

```
python scripts/parity_check.py            # full suite, ~2 min
python scripts/bench_env.py --official    # throughput numbers
```

Role going forward: source of truth for Rust parity fixtures; dev/debug
engine; scripted-bot & CMA-ES rollouts on CPU nodes.

## Stage 2 — `kfarm-core` Rust crate (the actual rewrite)

PyO3 + maturin extension, modeled on IsaiahPressman/kaggle-orbit-wars (Rust
rules engine + Python PPO — 1st place Orbit Wars) and the pkmn lessons
(obs-shm, native encode).

### State layout (struct-of-arrays per env)

```
tiles:   kind u8 (EMPTY/LOCKED/WEED/PLANT/COOP/PASTURE) × [2][100]
         species u8 (crop|animal id), planted_day i8, yield_units u8,
         flags u8 (watered/fed/cared/fert_avail), consec u8,
         fert_until i8, care_bonus u8, lifespan_step i16
farm:    money f64[2], farmer_pos u8[2], hands u8[2][MAX_HANDS],
         n_hands u8[2], hires_today u8[2], quadrants u8[2]
private: shed u16[2][12], seeds u16[2][5], unit_inv u16[2][MAX_UNITS][12]
market:  inventory i32[9]  (prices derived on demand)
town:    shop_counts u8[8], n_instances u8
clock:   t u16, seed u64
```

No allocation on the step path; episode state ~1 KB → cache-resident.

### Exact parity with stage 1

- Port CPython's MT19937 (`random.random()` = `genrand_res53`; int seeding via
  `init_by_array`) so weed/shop rolls match bit-for-bit. Small, well-specified;
  the `rand_mt` crate is a starting point.
- Fixture protocol: stage 1 emits, for N seeds × agent scripts, the per-turn
  xxhash of a canonical state serialization + final rewards → JSON fixtures in
  `tests/fixtures/`. Rust must reproduce every hash. Regenerate fixtures only
  via stage 1, never by hand.

### In-core observation encoding + masks (the real win)

The Rust step writes, directly into caller-provided (shared-memory) numpy
buffers, per env and per seat:

- token features, schema v1 (frozen below): own-tiles [100, C_tile],
  opp-tiles [100, C_tile], products [9, C_prod], units [MAX_UNITS, C_unit],
  globals [C_glob]
- legality masks for every action head (unit-op 44, quantity, sell/buy
  buckets, hire, land)
- reward / done flags

Python never touches per-tile dicts during collection. This mirrors the
`--native-encode --obs-shm` path that took the pkmn trainer from 12→2.6 s/iter.

### Action interface (factored heads, frozen v1)

Flat int arrays per head (see design log / README): per-unit op ∈ [0,44),
per-unit qty ∈ {one, all}, per-product sell bucket ∈ {0, 1, ¼, ½, all},
buy buckets (wheat, fertilizer) ∈ {0,1,2,4,8,16}, hire ∈ [0,4), land ∈ {0,1}.
Grounding (order assembly: sells desc revenue → buys → hire → land, cap 10,
PLANT deconfliction) happens inside Rust so the Python side only ever sees
tensors. v2 option: swap sell buckets for a truncated discretized logistic
head (Orbit Wars fleet-size pattern) — grounding layer stays unchanged.

### VecEnv

`KfarmVecEnv(n_envs, seeds, config)` → `step(actions) -> (obs, masks, rewards,
dones)`, batched over envs with rayon; auto-reset on done; **both seats
returned every turn** (self-play: one policy forward for 2·n_envs
observations). GIL released during step.

### Build & deploy on Eden

- Local dev: Windows build via maturin, tests with the same fixtures.
- Cluster: `rustup` in `$HOME` on the login node (compiles are fine there) or
  a manylinux wheel built in Docker and `scp`'d. Respect the cluster rules: LF endings,
  `numpy<2` on the login node, venv under `~/src/kaggle-farm/.venv` via uv.
- The wheel has zero runtime deps beyond numpy → no cluster-side surprises.

### Targets

- ≥100k turns/s/core with random-legal actions **including obs encoding**
  (stage 1 does 11k without encoding; Rust SoA + no allocation should clear
  this comfortably; verify with `benchmark_envs`-style script).
- ≥2M agent-SPS per 48-core node → a 1–5M-param model on one A100/H100 will
  be the bottleneck, which is the correct place for the bottleneck to be.

## Stage 3 — GPU-resident env: rejected (for now)

The step function is branch-heavy dict-like logic (market lockstep, per-tile
state machines) — a poor SIMT fit, and CPU stage 2 already over-feeds a
single-GPU trainer at our model scale. Revisit only if models grow >50M params
or profiling shows env wait dominating the PPO update. (Reference exists if
needed: Cleway/Distributed_Orbit_Wars, C++/CUDA env, 15k SPS on one 5090.)

## Execution order

1. ~~Stage 1 engine + parity + bench~~ **done, this commit**
2. Fixture emitter (stage 1) + `rust/` crate skeleton with MT19937 + state
   structs; hash-parity green on fixtures
3. Step function port; full fixture parity; VecEnv + rayon
4. Obs schema v1 encoder + masks in Rust; Python-side schema mirror asserts
   shapes/dtypes
5. Bench on Eden CPU nodes (single `ssh`, no spam); freeze numbers
   in this doc
6. Only then: PPO trainer wiring (separate doc)

## Risks

- **Upstream engine drift**: pin `kaggle-environments==1.32.6`; parity suite
  re-run on every bump; watch competition forum for balance patches.
- **MT19937 subtlety**: weeds/shops only — if exact porting stalls, fallback
  is "parity-mode" (call into a tiny MT table precomputed per seed·day by
  stage 1) while keeping fast-mode RNG free; strategic impact of weed RNG is
  negligible but parity is non-negotiable for fixtures.
- **Market lockstep worst case**: unit-at-a-time loop is O(units sold); a
  100-unit dump = 100 cheap iterations; the official 100k-iteration escape cap
  is preserved.

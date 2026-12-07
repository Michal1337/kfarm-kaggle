# kaggle-farm

RL agent for the [Kaggriculture](https://www.kaggle.com/competitions/kaggriculture)
Kaggle simulation competition (two-player farming sim, shared dynamic market,
719 action turns, $50k prize pool, final deadline 2026-09-30).

## Layout

```
kfarm/            framework-free Kaggriculture engine (parity-exact port) + agents
scripts/          parity_check.py (vs official engine), bench_env.py
docs/             ENV_REWRITE.md — env speedup plan of record (stage 2 = Rust)
```

## Quickstart

```bash
pip install "kaggle-environments==1.32.6"   # only needed for parity checks
python scripts/parity_check.py              # full state diff vs official, ~2 min
python scripts/bench_env.py                 # throughput
```

```python
from kfarm import Engine, AGENTS
eng = Engine(seed=42)
rewards = eng.run([AGENTS["starter"], AGENTS["starter"]])   # ~66 ms/episode
```

## Status

- [x] Engine port, bit-exact parity vs official 1.32.6 (all branches, RNG incl.)
- [x] 53x faster than the official framework (11k turns/s/core)
- [x] Obs/action schema v1: entity tokens, exact legality masks, grounding (kfarm/rl/spec.py)
- [x] Entity-token transformer + truncated-logistic sell head (kfarm/rl/model.py)
- [x] PPO self-play trainer: GAE, last-best teacher KL, 70% promotion gate (kfarm/rl/ppo.py)
- [x] Tests green: masks (6,978 ops), grounding, logp consistency, smoke train, CUDA run
- [ ] Rust `kfarm-core` (VecEnv + in-core obs encoding) — see docs/ENV_REWRITE.md; Python
      encoder is the current bottleneck (~90 agent-SPS serial vs 22k engine-only)
- [ ] First real training run on Eden (no jobs launched yet)
- [ ] Kaggle submission `main.py` + weights bundling (needs: accept rules on Kaggle)

Train / eval:

```bash
python tests/test_rl_stack.py
python scripts/train_ppo.py --config configs/baseline.yaml
python scripts/eval_match.py --a runs/baseline/checkpoint_last_best.pt --b starter --games 20
```

## Design decisions (log)

- Entity-token transformer; factored constant-size action heads read off
  entity tokens (per-unit op head 44-way, per-product sell buckets, buy/hire/
  land heads); no autoregressive action tokens. Rationale + Orbit Wars
  1st-place evidence: see conversation log / docs.
- Sell quantities as shed-fraction buckets v1; truncated discretized logistic
  (Orbit Wars fleet-size pattern) as v2 upgrade.
- References: IsaiahPressman/kaggle-orbit-wars (architecture, PPO playbook),
  Cleway/Distributed_Orbit_Wars (GPU env, not needed yet).
```

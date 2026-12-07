# Hyperparameter plan (v2 launch)

## Frozen (do not sweep)

| Knob | Value | Why |
| --- | --- | --- |
| gamma / reward | 1.0, terminal win (+1/-1/0) | structural; OWL |
| gae_lambda | 0.95 | OWL, never touched by winner |
| clip / vf_clip / vf_coef | 0.2 / 0.2 / 0.5 | OWL & PPO canon |
| ppo_epochs / horizon | 1 / 64 | OWL |
| max_grad_norm | 0.5 | OWL |
| teacher_kl_coef / promote | 1e-3 / 0.70 | OWL last-best recipe |
| normalize_advantages | **false** (reverted to OWL) | scout runs 1-2 both collapsed: per-minibatch normalization amplifies critic noise to unit-scale gradients in near-tie regimes; zero-init critic covers cold start on its own |
| critic init | zeros | our cold-start finding |
| arch micro (init, pre-norm, plan/value tokens) | as built | OWL conventions |

## Scouted (one knob at a time, 1.2M model, ~150M-step runs ≈ 4h @ 9.7k SPS)

Anchor = configs/a100.yaml values. Judge by eval win-rate-vs-last-best
trajectory + promotions (NOT loss curves). Shared eval seed set across runs.

1. **lr** ∈ {1e-4, 3e-4, 1e-3}, lr_schedule=flat while scouting
2. **ent_coef** ∈ {1e-4, 1e-3, 3e-3} around the lr winner
3. **n_envs** ∈ {512, 1024, 2048} (expect: bigger = stabler; pair with lr↓)
4. **reward_mode** win vs margin (game-specific unknown: margin is denser)

Budget: ~8 runs ≈ 2 A100-days (or H200 MIG slices). Then freeze recipe →
22M long run, cosine to 10% floor, manual warm restarts on plateau
(expect to lower LR substantially after the first tens of millions of steps —
Isaiah's observation, ours to confirm).

## Scout log (2026-08-14)

1. **anchor** (win, ent 1e-3, norm on): learned farming 0→1380 money,
   promotion @200 — then mirror-self-play tie trap (identical outcomes → no
   win-gradient), 400-update plateau, entropy collapse 12.8→0.85, degraded.
2. **margin** (margin, ent 3e-3, norm on): moved again (KL 0.007) but
   collapsed harder by +200 updates (money→0.2, entropy→1.1). Norm-amplified
   critic noise identified as the shared root cause of both collapses.
3. **margin2** (margin, ent 3e-3, norm off): collapsed same way. Probe of the
   "healthy" ckpt-200 revealed the truth: the policy NEVER farmed — 1380 money
   was residual unspent capital (do-nothing attractor). All win/margin arms
   were noise around it; exploration across the ~50-action unprofitable
   farming prefix is the real problem.
4. **econ scout** (potential-based shaped reward): farming chain unlocked
   within 26M steps (plants/harvests/sales all >0 and compounding); banking
   absent (money ~20 vs starter 3474; 0-32 head-to-head).
5. **A/B/C @55M steps each** (A econ | B econ+melt48 | C econ+melt vs
   scripted starter): production strong everywhere (harvest 160-227/ep,
   revenue 24-31k), banking ~10 in all arms — no differentiation. Autopsy:
   sold_units >> harvested (buy-resell churn at fert/wheat prices, value-
   neutral); net cash = exactly -3000 start capital per seat; melt was
   irrelevant because nothing is held to the end (constant selling).
   Deterministic play much lazier than stochastic (PASS 57-69%) — policy
   still entropy-carried at this depth. The leak is CONTINUOUS unit
   economics (sell-into-self-made-gluts + input overspend), not terminal
   holding.

**Next-round hypothesis (not yet run): liquidation-marked phi** — value held
stock and growing yield at the marginal dump price `price(inv + own_stock)`
(already computed for obs) instead of spot. Shaping then stops crediting
glut-doomed production at fantasy prices: over-production and pointless
buy-churn become immediately negative in-reward; restraint, diversification
and sell-timing become the profitable gradient. Telescoping unbiasedness is
preserved (any phi qualifies). Pair with a longer run; C-style opponent
bootstrap optional.

## Long-run watchlist

- win-rate vs last-best trending to 70% then resetting (healthy churn)
- entropy: slow decline OK; cliff = raise ent_coef or lower lr
- approx_kl vs target 0.03 (frequent early-stops = lr too high)
- ep_money_mean growth = absolute skill; margins = relative skill
- aux margin explained variance (representation health)

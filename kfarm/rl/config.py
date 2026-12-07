"""Training configuration. Defaults follow OWL's PPOConfig where applicable
(horizon 64, 1 epoch, gamma 1.0 for win rewards, lambda 0.95, clip 0.2,
vf 0.5, grad-norm 0.5, target-KL 0.03, last-best teacher KL 1e-3) — each
deviation is justified in docs/RL_STACK.md.
"""

from dataclasses import dataclass, field, asdict
from pathlib import Path

try:
    import yaml                      # optional: only to_yaml/from_yaml need it
except ImportError:                  # (e.g. the shared venv-bw stack)
    yaml = None

from .net import ModelConfig


@dataclass
class EnvConfig:
    backend: str = "torch"             # "torch" (vectorized, on-device) | "python"
    # env speed knobs. Measured on RTX PRO 6000 (see docs/RL_STACK.md):
    # compiling unit+obs is ~2x at N<=1024 (launch-bound) and neutral at
    # N>=4096 (bandwidth-bound). market "fast" costs nothing and pays on
    # dump-heavy play. Defaults follow that: compile below 2048 envs.
    compile_unit: bool = True
    compile_obs: bool = True
    # compile the env step's phase methods (needs market "static"; subsumes
    # compile_unit). The exact-n action space made "fast" lockstep-bound, so
    # static+compile_step is the TRAINING DEFAULT (see RL_STACK.md). Static
    # is engine-exact: same-item cross-player interleaves resolve in closed
    # form (_resolve_pair_mixed, tests/test_pair_market.py); the old ">16
    # units drop the remainder" approximation no longer exists. Parity
    # harnesses still pass "fast"/"loop" explicitly.
    compile_step: bool = True
    # whole-turn CUDA graph replay (static mode, eager path; overrides the
    # compile_* flags). Off by default until validated in a full training run.
    env_graphs: bool = False
    compile_env_max_envs: int = 2048   # above this, unit/obs compiling stops helping
    market_mode: str = "static"
    # staggered episodes: 30 groups offset by whole days (period padded to
    # 720 with one idle step). Every rollout then contains all game phases
    # AND terminals (1/30 of envs finish every 24 steps) — fixes the synced
    # design's phase-homogeneous buffers and 1-in-11 terminal cadence while
    # keeping short horizons. Parity harnesses require stagger=False.
    stagger: bool = False
    n_envs: int = 256
    # PER-RANK count. n_envs_total pins the GLOBAL count instead: the trainer
    # sets n_envs = n_envs_total // world_size, so the same yaml collects the
    # same amount of data per update on any number of ranks.
    n_envs_total: int | None = None
    n_workers: int = 0                 # python backend only; 0 = serial
    reward_mode: str = "margin_econ"   # the only mode; the rest were removed 2026-09-15
    econ_melt_turns: int = 0           # econ only: melt asset-phi over last N turns (0=off)
    margin_econ_beta: float = 0.0      # margin_econ only: shared-fate own-phi weight (0=pure zero-sum)
    margin_econ_gap_coef: float = 1.0  # scale on gap potential + terminal sign (0=pure own-wealth stage 1)
    margin_econ_own_src: str = "melted"  # beta own-pot base: melted | money | revenue
    margin_econ_own_pot: str = ""        # own-pot compression override: "" = share gap's | symlog | sqrt | linlog
    value_land: bool = False           # quadrants valued in phi at cumulative purchase price
    margin_econ_symlog: bool = False   # margin_econ only: compressed gap potential — O(5) value targets at any margin scale
    margin_econ_pot: str = "symlog"    # compression: symlog | linlog | sqrt | linear (value/cap, constant credit per coin)
    margin_econ_cap: float = 200000.0  # "linear" mode normalizer: pot = value / cap
    # start-state endowment (TRAINING envs only; eval always starts bare)
    start_endowment_frac: float = 0.0    # fraction of episodes started with a head start
    start_endowment_animals: int = 3     # max placed animals in an endowed start
    start_endowment_quads: int = 2       # max EXTRA quadrants in an endowed start
    start_endowment_wheat: int = 20      # shed wheat (feeding requires carrying wheat)
    start_endowment_money: int = 0       # extra day-0 cash: poses ACQUISITION as the live decision
    # reference-state starts: real recorded mid-game farms (see
    # scripts/extract_ref_states.py). Applied BEFORE the synthetic endowment.
    ref_state_bank: str = ""             # path to the extracted .pt bank
    ref_state_frac: float = 0.0          # fraction of TRAINING episodes started from one
    # value held stock at what selling it would actually fetch (prefix-sum
    # walk down the price curve) instead of units x current quote. Off keeps
    # the legacy mark-to-market phi, under which every sale booked a loss.
    # reader channel 8 (the opponent's selling RATE). False feeds a
    # constant zero, which is what every model before 2026-09-15 saw.
    opp_sell_feat: bool = True
    # the two engine-facing switches the l99_h64 reproduction can toggle:
    # the tracker's floor/midnight outflow cap (2026-09-13) and the mask
    # that forbids dropping into a full shed (cleanup, 2026-09-16)
    track_visible_cap: bool = True
    mask_shed_room: bool = True
    # False: no verb legality masks at all. Every op is offered on every
    # active unit and every hire/land option is open; the engine (and the
    # torch env, which guards each op the same way) no-ops what is illegal.
    # The policy then learns legality from wasted turns. sell_upper stays:
    # it is a quantity bound for the amount head, not a verb mask.
    legality_masks: bool = True
    phi_liquid: bool = False
    # stream premium: advance credit on a placed, fed animal's remaining
    # base deliveries (beta = confidence, 0 = off) -- makes acquisition
    # visible at the buy/place step instead of 192+ steps later
    phi_stream_beta: float = 0.0
    # tile-bound goods (standing yield, pending, stream) valued at this
    # fraction of the curve; shed/carried at par (1.0 = off) -- prices
    # tile risk and makes pickup/harvest a same-step positive
    phi_tile_discount: float = 1.0
    # split the animal stream into BASE (ungated: production is pure day
    # arithmetic on a living animal) and BONUS (gated on fed-last-night: the
    # care bonus is what turns 12 milk a game into ~39, and had no forward
    # term at all). Moves the feed gate onto the tier that earns it.
    phi_stream_tiers: bool = False
    # stream at MAX EFFICIENCY: every remaining delivery that fits, each at
    # the size a fully cared and fed animal delivers (the next one at the
    # best it can still reach from the live bank). Tile stock is ignored;
    # the ramp keeps pricing the next delivery from live state. Replaces
    # the tiers stream when on.
    phi_stream_max: bool = False
    # crops get the animal treatment: ramp to the next harvest, forward
    # stream of the harvests after it (repeat-yielding crops only), the
    # water+fertilise doubling, and a gate so a crop that cannot ripen
    # before the bell is worth nothing. Fixes phi paying +250 to plant a
    # melon (worth 170) and 0 to plant a strawberry (worth 380).
    phi_crop_streams: bool = False
    # one-shot crops (wheat, carrot, melon) at max efficiency: the units on
    # the plant in full plus every window watering still to come, capped at
    # max_yield (fertilised days count 2 once applied). No ramp: their units
    # arrive at the WATER action, not on a clock. Needs phi_crop_streams.
    phi_crop_oneshot_max: bool = False
    # recurring crops (tomato, strawberry) at max efficiency: every remaining
    # production at 1, plus 1 for each inside an applied fertiliser window
    # (watering assumed); the ramp's next size is capped by the held stock.
    # Needs phi_crop_streams.
    phi_crop_recur_max: bool = False
    # animal and crop ramps keep the first-cycle length through the day the
    # first delivery lands (it switched a day early: a drop the night before)
    phi_first_cycle_fix: bool = False
    # value only goods that physically exist (shed, carried, on a tile or
    # plant, dropped manure), crops and animals alike: no ramps, streams,
    # manure nights or ripeness scaling. Needs phi_terminal_zero; the forward
    # switches and value_land must be off.
    phi_goods_only: bool = False
    # value animals only by what they will produce, with no purchase price in
    # phi: buying is then a flat -price on every day and the total is exactly
    # (output - price) at every point in the season
    phi_animal_produce_only: bool = False
    # same for crops: no seed price / standing-plant cost basis in phi, only
    # the harvests the crop will actually deliver
    phi_crop_produce_only: bool = False
    # no melt: everything valued by production self-closes at the bell, so the
    # only terminal rule needed is to drop unsold produce on the last step
    phi_terminal_zero: bool = False
    # manure stream: a placed animal makes one fertilizer every night,
    # unconditionally, and phi counted none of it. One cow's season is 29
    # fertilizer (2819 on the day-0 book) against 11 milk (1645). 0 = off.
    phi_manure_beta: float = 0.0
    # melt curvature: mw = (rem/melt_turns)^exp. 1.0 = linear (classic);
    # <1 = flat early / aggressive late (hold-for-scarcity viable)
    econ_melt_exp: float = 1.0
    margin_econ_sign_coef: float | None = None  # terminal sign scale; None = follow gap_coef (legacy)
    opponent: str = "self"             # "self" (mirror self-play) | "starter" (scripted seat 1)
    seed0: int = 0


@dataclass
class PPOTrainConfig:
    total_updates: int = 2000
    horizon: int = 64
    ppo_epochs: int = 1
    minibatch_size: int = 2048         # PER-RANK transitions per minibatch
    # DDP averages gradients across ranks, so the batch behind one optimizer
    # step is world_size x minibatch_size. minibatch_global pins THAT instead:
    # the trainer sets minibatch_size = minibatch_global // world_size.
    minibatch_global: int | None = None
    # Split each minibatch into this many forward/backward chunks, summing
    # gradients before one optimizer step. A memory lever only: rows per
    # step, step count, clip and KL cadence are unchanged. Needed where the
    # batch does not fit (the 11M at 65536 wants 108 GB/rank; a MIG slice
    # has 70 and an H100 80).
    grad_accum: int = 1
    gamma: float = 1.0
    gae_lambda: float = 0.95
    # two-lambda: separate lambda for VALUE TARGETS (None = use gae_lambda).
    # With horizon=719 full-episode rollouts, value_lambda=1.0 makes value
    # targets pure Monte-Carlo outcome labels at every depth.
    value_lambda: float | None = None
    # "mse": clipped regression toward GAE returns (classic). "winner_ce":
    # OWL winner-CE — binary cross-entropy of p(win)=(value+1)/2 toward the
    # distributional GAE(lambda) winner target. Requires critic_mode softmax,
    # reward win, gamma 1, vf_clip_coef None.
    value_loss: str = "mse"
    clip_coef: float = 0.2
    vf_clip_coef: float | None = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 1e-3             # small models need more exploration than OWL's 1e-6
    aux_margin_coef: float = 0.25
    max_grad_norm: float = 0.5
    target_kl: float | None = 0.03
    # numbered checkpoint_XXXXXX.pt cadence (0 = off). checkpoint_latest is
    # the crash-resume file; snapshots are the warm-restart/rollback history.
    snapshot_every: int = 500
    # teacher-KL logp cache before the update loop. Set false for full-episode
    # rollouts (cache would be ~100GB); teacher then evaluated per-minibatch.
    teacher_prepass: bool = True
    # stream the teacher's forwards into COLLECT on a side CUDA stream
    # (pkmn --teacher-prepass-collect): they overlap env stepping instead of
    # serially extending update. Falls back to the bulk update-time prepass
    # when off/unavailable; event barriers order buffer-write -> teacher-read
    # -> cache-index (the race class that killed pkmn's first attempt).
    teacher_prepass_collect: bool = False
    normalize_advantages: bool = True  # deviation from OWL(False): stabilizes
    # seat-swap data augmentation (joint arch): mirror half of every
    # minibatch so training data is exactly seat-exchangeable — seat-
    # conditioned role conventions (the 68/32 presser/yielder split) get
    # counter-trained by their own reflection. See kfarm/rl/symswap.py.
    seat_swap_aug: bool = False
                                       # sparse-reward cold start at small batch
    lr: float = 3e-4
    lr_schedule: str = "cosine"        # "cosine" (warmup + cosine to floor) | "flat" (warmup + constant)
    lr_min_ratio: float = 0.1          # cosine floor as a fraction of lr — never decays to 0
    warmup_updates: int = 20
    adam_betas: tuple = (0.9, 0.999)
    # last-best teacher (OWL teacher_mode="last_best"); targets precomputed
    # once per rollout (teacher pre-pass), not per minibatch
    teacher_kl_coef: float = 1e-3
    # exploration floor per head: mix this share of uniform-over-legal into
    # the head's distribution at collect AND update (net.floor_mix), so every
    # legal option keeps probability >= eps / n_legal. Supported heads:
    # animal_gate (per species, 2 options), land_stage (no-buy + the one live
    # buy). Argmax play is unchanged. Empty = off.
    explore_floor: dict = field(default_factory=dict)
    # kickstarting (E-A): teacher = FIXED checkpoint instead of last-best.
    # KL(pi||teacher) anchors RL to the BC prior while closed-loop play is
    # repaired; anneal coef -> teacher_kl_anneal_to over anneal_updates
    # (0 updates = no anneal). Active from update 0 (no promotion gate).
    teacher_fixed_path: str = ""
    teacher_kl_anneal_to: float = 0.0
    teacher_kl_anneal_updates: int = 0
    # league training: fraction of GAMES whose seat 1 is driven by the
    # (fixed) teacher net during collect. Those rows are executed in the env
    # but excluded from every loss term (train_row_w), like opponent="starter".
    opponent_mix_frac: float = 0.0
    # THE LEAGUE. Frozen opponents for the mixed rows: checkpoint paths, or
    # the sentinel "last_best" for the drifting promoted self. With a pool,
    # the opponent games are split evenly across members (static slices).
    # Why: mirror self-play cannot teach market suppression -- two copies of
    # one policy want the same goods on the same turns and the interaction
    # cancels in the gap reward. The ladder gap that start-state diversity
    # could not close (h2h sign stayed wrong at 59%) is the opponent
    # distribution; denial only pays against a stranger on a different
    # schedule. Pre-v3 pool checkpoints are zero-pad migrated at load.
    opponent_pool: list[str] = field(default_factory=list)
    # eval gate opponent: path to a frozen STRONG checkpoint that replaces
    # the scripted starter as the absolute yardstick (empty = starter).
    # The starter saturated at wr 1.000 long ago and its money column
    # measures extraction against a passive bot, which stopped predicting
    # ladder strength (2026-08-27: sub12 had record eval money and the
    # worst rating). Gates also run DETERMINISTIC — deploy is argmax, so
    # the gate should score the policy that actually plays.
    eval_ref_path: str = ""
    # throughput knobs
    bf16: bool = True                  # autocast update + teacher pre-pass + collect
    fused_adam: bool = True            # CUDA fused optimizer
    # torch.compile the model trunk+heads. Measured on RTX PRO 6000 @N=1024:
    # update 33.9k -> 43.9k SPS, total 13.8k -> 15.9k (+15%). Warmup is a
    # one-off ~1 min, amortized over any real run.
    compile: bool = True
    collect_graphs: bool = True        # CUDA-graph (reduce-overhead) act() path
    # "full": compile _distributions/_infer_act (classic). "trunk": compile
    # only the transformer (_streams); heads/grids/sampling stay eager —
    # OWL's model_compile="trunk". REQUIRED on torch 2.11 (venv-bw/stud-3):
    # its inductor miscompiles v2's update path to NaN even in fp32
    # (diag_v2b job 1753152: compile=NaN, eager=clean, both precisions).
    compile_scope: str = "full"
                                       # when compile is on
    # evaluation & promotion
    eval_every: int = 50
    # TOTAL games per gate, split across ranks and clamped to env width. The
    # env is launch-bound, so a gate wave costs ~the same wall-clock at any
    # width — always run FULL width. At n_envs=8192 x 2 ranks: 16384 games,
    # promotion-gate sigma ~±0.4% (was 16-32 games / ±9-12%: gate flapping).
    eval_games: int = 16384
    promote_threshold: float = 0.70    # Isaiah's new-best gate
    checkpoint_every: int = 25


@dataclass
class TrainConfig:
    run_name: str = "baseline"
    out_dir: str = "runs"
    device: str = "auto"
    env: EnvConfig = field(default_factory=EnvConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    ppo: PPOTrainConfig = field(default_factory=PPOTrainConfig)

    def validate(self):
        assert self.env.backend in ("torch", "python")
        assert self.env.reward_mode == "margin_econ"
        assert self.env.backend == "torch", "the shaped reward lives in the torch env"
        assert not self.env.phi_crop_oneshot_max or self.env.phi_crop_streams, \
            "phi_crop_oneshot_max lives inside the crop-stream block"
        assert not self.env.phi_crop_recur_max or self.env.phi_crop_streams, \
            "phi_crop_recur_max lives inside the crop-stream block"
        if self.env.phi_goods_only:
            e = self.env
            assert e.phi_terminal_zero, "goods-only phi needs the money-only terminal"
            assert e.phi_stream_beta == 0.0 and e.phi_manure_beta == 0.0,                 "goods-only phi: no streams, no manure nights"
            assert not (e.phi_crop_streams or e.phi_stream_max or e.phi_crop_oneshot_max
                        or e.phi_crop_recur_max), "goods-only phi: forward switches off"
            assert not e.value_land, "goods-only phi: land is not a good"
            assert e.phi_animal_produce_only and e.phi_crop_produce_only,                 "goods-only phi: no cost basis for seeds or animals"
        assert self.env.opponent in ("self", "starter")
        for h, v in (self.ppo.explore_floor or {}).items():
            assert h in ("animal_gate", "land_stage"), "explore_floor: unsupported head %s" % h
            assert 0.0 <= float(v) < 0.5, "explore_floor %s: eps must be in [0, 0.5)" % h
        if self.env.opponent == "starter":
            assert self.env.backend == "torch"
        assert self.ppo.grad_accum >= 1
        assert self.ppo.lr_schedule in ("cosine", "flat")
        assert 0.0 < self.ppo.lr_min_ratio <= 1.0
        self.model.validate()
        if self.env.backend == "python" and self.env.n_workers:
            assert self.env.n_envs % self.env.n_workers == 0

    # ------------------------------------------------------------------- io

    def to_yaml(self, path):
        if yaml is None:                 # convenience dump; not load-bearing
            return
        Path(path).write_text(yaml.safe_dump(asdict(self), sort_keys=False), encoding="utf-8")

    @classmethod
    def from_yaml(cls, path):
        assert yaml is not None, "pyyaml not installed in this environment"
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        return cls.from_dict(raw)

    @classmethod
    def from_dict(cls, raw):
        env = EnvConfig(**raw.get("env", {}))
        model = ModelConfig(**raw.get("model", {}))
        ppo_raw = dict(raw.get("ppo", {}))
        if "adam_betas" in ppo_raw:
            ppo_raw["adam_betas"] = tuple(ppo_raw["adam_betas"])
        ppo = PPOTrainConfig(**ppo_raw)
        cfg = cls(
            run_name=raw.get("run_name", "baseline"),
            out_dir=raw.get("out_dir", "runs"),
            device=raw.get("device", "auto"),
            env=env, model=model, ppo=ppo,
        )
        cfg.validate()
        return cfg

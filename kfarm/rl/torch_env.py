"""Torch-vectorized Kaggriculture environment (GPU- or CPU-resident).

All N envs (2 players each) stored as batched tensors; step() is masked tensor
ops — no Python per-tile loops, no obs encoding pass, no H2D transfers when
run on the training device. Mechanics are a faithful vectorization of
kfarm.engine (itself parity-locked to the official engine); the parity driver
(scripts/parity_torch_env.py) compares full state trajectories.

Deliberate deviations from the reference (documented, review-approved):
  * Synchronized clock: all envs share one scalar turn counter (fixed-length
    episodes auto-reset together). This is already true of the Python vec env.
  * Exogenous randomness: weed spawns and shop draws are inputs to step()
    (`events`). Training uses an internal torch RNG; parity tests replay the
    exact events recorded by the Python reference engine. This decouples
    mechanics parity from Python-MT19937 bit parity.
  * Item ordering: DROP and the end-of-day inventory dump process items in
    fixed CARRYABLE order, where the reference follows dict insertion order.
    Divergence is only observable when the shed overflows mid-dump (order
    decides which items are discarded); parity sweeps therefore run with a
    large shedCapacity, plus targeted unit tests for the overflow rule itself.

Action input = the model's head-native samples (spec.ACTION_SPEC), [2N, ...]
row-major (row = 2*env + seat). Grounding (sell counts, strategic-reserved
market queue under the 10-order cap, PLANT deconfliction) happens in here,
from pre-step state, exactly like spec.ground_actions.
"""

import math

import torch

from . import spec
from ..constants import (
    ANIMALS, CROPS, LAND_PRICES, MARKET_PARAMS, PRODUCTS, SHOPS,
)

# Board dims and tile kinds are defined in spec (they derive from its lists).
# Re-exported here because most of the stack imports them from torch_env.
from .spec import (K_LOCKED, K_EMPTY, K_WEED, K_COOP, K_PASTURE, K_PLANT,
                   G, P, U, NI, NP, NC, NA, WHEAT, FERT)
SHED_TILES = [44, 45, 54, 55]          # (4,4) (5,4) (4,5) (5,5) as y*10+x
SPAWN_TILE = 44
FUNC_ID = {"linear": 0, "sq": 1, "sqrt": 2, "log": 3, "log10": 4, "hinge": 5}
HINGE_GAIN = 8.0                     # official kaggriculture.py @ 1.32.7
# order types in the compiled market queue
OT_NONE, OT_SELL, OT_BUYP, OT_HIRE, OT_LAND, OT_SEED, OT_ANIM = 0, 1, 2, 3, 4, 5, 6
# hire cost = fib(n) for the n-th hire of the day. Must cover MAX_HANDS hires
# or late hires would be undercharged relative to the reference engine.
_FIB = [1, 1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144, 233, 377, 610, 987,
        1597, 2584, 4181, 6765, 10946, 17711, 28657, 46368]
assert len(_FIB) > spec.MAX_HANDS, "fib table must cover every legal hire"
_FIB_MAX = len(_FIB) - 1
# "econ" = potential-based dense shaping whose per-episode sum telescopes to
# exactly (final money - starting money): unbiased for the true objective,
# but every link of the farming chain pays out the moment it happens.
REWARD_MODES = ("margin_econ",)
# "logratio" = TERMINAL-ONLY smooth soft-sign: r0 = tanh(log((m0+1)/(m1+1)))
# at the bell, r1 = -r0, zero elsewhere. Graded credit at coin-level margins
# (no sign() dead zone), saturating past ~7:1 ratios. The sparse-terminal
# unshaped experiment on the mature stack.
# "wealth" = pure economy maximization: r = d symlog((phi_own-3000)/1000)
# per seat, independent (positive-sum), and NO terminal write-off — final
# potential keeps full phi (coins + farm value). Telescopes to
# symlog(total wealth created). No gap, no sign, no liquidation pressure:
# the ceiling-hunting objective.
# "margin_econ" = econ antisymmetrized: r = d(phi_self - phi_opp)/1000, the
# zero-sum gap potential. Episode sum telescopes to (money0 - money1)/1000
# per seat0, plus a +-1 terminal win bonus. Potential-based shaping of the
# +-1 game -> same optimal policy, dense competitive credit every step.


def _quad_order_idx():
    """Tile -> unlock-order index: NW=0 (initial), NE=1, SW=2, SE=3."""
    order = {"NW": 0, "NE": 1, "SW": 2, "SE": 3}
    out = []
    for y in range(10):
        for x in range(10):
            q = ("N" if y < 5 else "S") + ("W" if x < 5 else "E")
            out.append(order[q])
    return out


class TorchVecEnv:
    def __init__(self, n_envs, device="cpu", reward_mode="margin_econ",
                 seed=0, episode_steps=720, shed_capacity=100, weed_chance=0.005,
                 starting_money=3000.0, event_source="internal", obs_mode="rows",
                 econ_melt_turns=0, margin_econ_beta=0.0,
                 margin_econ_gap_coef=1.0, margin_econ_own_src="melted",
                 margin_econ_own_pot=None, value_land=False,
                 margin_econ_symlog=False, margin_econ_pot="symlog",
                 margin_econ_cap=200000.0, margin_econ_sign_coef=None,
                 start_endowment_frac=0.0, start_endowment_animals=3,
                 start_endowment_quads=2, start_endowment_wheat=20,
                 start_endowment_money=0,
                 ref_state_bank=None, ref_state_frac=0.0,
                 phi_liquid=False, phi_stream_beta=0.0, phi_tile_discount=1.0,
                 econ_melt_exp=1.0,
                 phi_stream_tiers=False, phi_stream_max=False, phi_manure_beta=0.0,
                 phi_crop_streams=False, phi_crop_oneshot_max=False,
                 phi_crop_recur_max=False, phi_first_cycle_fix=False,
                 phi_goods_only=False,
                 phi_animal_produce_only=False,
                 phi_crop_produce_only=False, phi_terminal_zero=False,
                 market_mode="fast", compile_unit=False,
                 compile_obs=False, compile_step=False, static_buffers=False,
                 env_graphs=False, stagger=False, opp_sell_feat=True, track_visible_cap=True, mask_shed_room=True, legality_masks=True):
        assert reward_mode in REWARD_MODES
        assert obs_mode in ("rows", "joint", "v2")
        # lexicographic winner for reward_mode win: money decides as always;
        # EXACT money ties fall through to leftover asset value (shed, growing
        # plants, animals, land — land counted regardless of value_land). This
        # only diverges from pure money scoring on exact ties — which is the
        # 0-0 degenerate mass at from-scratch init (all games tied -> no +-1
        # signal at all); between competent policies exact ties are rare.
        # "static": no host syncs and a fixed kernel schedule per turn ->
        # the whole step is CUDA-graph capturable (closed form for every
        # index, plus a fixed number of lockstep rounds for the rare pair
        # cases the closed form does not cover).
        assert market_mode in ("fast", "loop", "static")
        self.obs_mode = obs_mode
        # "fast": closed-form prefix-sum market resolution (rare cases fall
        # back to the loop). "loop": the unit-at-a-time reference path.
        self.market_mode = market_mode
        # econ mode: melt the asset term of phi to zero over the last N turns
        # (0 = off). Spreads the terminal liquidation gradient over N steps;
        # telescoping to final money is unaffected (terminal phi still money).
        self.econ_melt_turns = econ_melt_turns
        # shared-fate blend for margin_econ: r = d(gap) + beta*d(phi_own).
        # beta=0 is pure zero-sum. beta>0 anchors banking with absolute value
        # the opponent's counter-play can't neutralize (anti race-to-bottom);
        # both terms are potential-based, so the objective stays
        # final_margin + beta*final_own_money + win bonus.
        self.margin_econ_beta = margin_econ_beta
        # scale on the competitive half (gap potential + terminal sign) of
        # margin_econ. 1.0 = classic. 0.0 = pure own-wealth curriculum
        # (stage 1): each seat maximizes own final money; shared market still
        # couples behavior. Small eps = competition as perturbation (stage 2).
        self.margin_econ_gap_coef = margin_econ_gap_coef
        # what the beta own-potential measures:
        #   melted  = money + w(t)*assets (classic: farming earns melting advances)
        #   money   = cash balance only (max banking pressure; taxes every buy)
        #   revenue = cumulative sell revenue (pays realized sales, ignores
        #             spending entirely — "earned money, not farming in general")
        self.margin_econ_own_src = margin_econ_own_src
        # value owned quadrants in phi at cumulative purchase price: land
        # purchases become wealth-neutral swaps (historically a full-price
        # phi LOSS — the structural reason no policy ever bought plots)
        self.value_land = value_land
        # compression for the OWN pot only; None -> share the gap's
        # margin_econ_pot. "log" on cumulative revenue is self-annealing:
        # strong at bootstrap (ignition), fading at maturity (competition
        # reclaims dominance) — sqrt there kept paying 4x at 70k and made
        # the warm S10 competitive-soft (best_wr 0.006 vs champion).
        self.margin_econ_own_pot = margin_econ_own_pot
        # symlog gap potential: Phi = symlog(gap/1000) instead of raw gap/1000.
        # Still potential-based (telescopes to symlog(final margin/1000) +- 1)
        # and exactly zero-sum (symlog is odd). Purpose: value targets stay
        # O(+-5) at ANY margin scale — the raw-gap critic met 20x target-scale
        # jumps mid-boom and destabilized (T0/M1b collapses, v-loss 1.3).
        # Objective shifts toward sign (20k-vs-2k wins ~1.3:1, not 10:1) —
        # closer to the tournament's sign-only scoring.
        self.margin_econ_symlog = margin_econ_symlog
        # potential transform: "symlog" compresses from the first coin (slope
        # 1/2 already at the 1000-coin knee); "linlog" is EXACTLY linear to
        # the knee then 1+ln (C1 there) — full-strength credit through the
        # sub-1000-coin banking race, log tails for the critic either way.
        self.margin_econ_pot = margin_econ_pot
        # "linear" mode normalizer: pot = value / cap, so the credit per coin
        # is CONSTANT at every wealth level (the compressed modes all decay —
        # at 26k the sqrt own-term pays ~2.6e-5/coin while the gap cusp pays
        # 20-60x that near parity, which is the measured plateau mechanism).
        # No clamp beyond the cap: a hard ceiling would recreate the log-era
        # flat spot. Targets stay O(1) at cap-scale wealth.
        self.margin_econ_cap = float(margin_econ_cap)
        # terminal sign scale. Historically the sign rode margin_econ_gap_coef,
        # so zeroing the dense gap term also deleted the terminal — decoupled
        # here; None keeps the old behaviour.
        self.margin_econ_sign_coef = (margin_econ_gap_coef
                                      if margin_econ_sign_coef is None
                                      else float(margin_econ_sign_coef))
        # Start-state endowment (TRAINING ONLY — eval envs must stay bare or
        # their numbers stop comparing to anything). A fraction of episodes
        # begin with land already unlocked and animals already placed and fed.
        # Purpose is credit assignment, not a handout: the policy never owns
        # an animal (0 placed in 512/512 audited games), so the critic never
        # learns that owning one is valuable, so the six-step acquisition
        # chain never gets positive advantage. Starting some episodes past
        # the chain lets the critic value those states; the acquisition
        # actions then inherit that value in ordinary bare-start games.
        self.start_endowment_frac = float(start_endowment_frac)
        self.start_endowment_animals = int(start_endowment_animals)
        self.start_endowment_quads = int(start_endowment_quads)
        self.start_endowment_wheat = int(start_endowment_wheat)
        self.start_endowment_money = float(start_endowment_money)
        # phi shape knobs (2026-08-25, docs/REBUILD.md "stream premium"):
        # beta>0 credits an animal's remaining base deliveries in advance
        # (gated on fed state); discount<1 values tile-bound goods below
        # shed/carried so pickup/harvest pay their last step. Both are
        # potential-based -- they move credit timing, never the objective.
        self.phi_stream_beta = float(phi_stream_beta)
        self.phi_tile_discount = float(phi_tile_discount)
        # fert premium (2026-08-26): value the FERTILIZED state — each
        # remaining fert-window day enables +1 extra yield unit (engine:
        # watered non-ongoing +2/water, ongoing +2/day). FERTILIZE was an
        # instant -100 with deferred payoff and no policy ever learned it
        # (probe: 258 fert bought/seat, 30 used). Priced on the curve at
        # the crop's product, so it is honestly positive on strawberry/
        self.econ_melt_exp = float(econ_melt_exp)
        # TIERED ANIMAL STREAM. The old stream gated ALL future deliveries on
        # "fed last night", which is backwards: `prod` (:2270) is pure day
        # arithmetic on a living animal, so base output does not depend on
        # feeding at all, while the care bonus -- the thing that turns 12 milk
        # a game into ~39 -- depends on it every single night and appeared
        # nowhere in the forward term. Tiers move the gate onto the tier that
        # earns it. Off by default: it changes phi for live runs.
        self.phi_stream_tiers = bool(phi_stream_tiers)
        self.phi_stream_max = bool(phi_stream_max)
        # MANURE. Every placed animal makes one fertilizer available each
        # night unconditionally (`fert_avail |= anim`, :2276) and phi counted
        # none of it -- not the unit on the tile, not the forward stream.
        # Measured on the day-0 book, one cow's season: 29 fertilizer = 2819
        # against 11 milk = 1645, and for ten cows 20619 against 6215,
        # because the fertilizer book is far deeper than the milk book.
        self.phi_manure_beta = float(phi_manure_beta)
        # CROP STREAMS. phi priced a crop's yieldu as stock in the shed, but
        # HARVEST needs age >= first_yield_day (:1136), so a melon paid its
        # full 250 on the planting turn for a unit that cannot be touched for
        # ten days and dies to two missed waterings. Meanwhile the two crops
        # that yield repeatedly paid ZERO at planting, so phi's incentive ran
        # backwards: +250 for melon (worth 170) against 0 for strawberry
        # (worth 380). This gives crops the animal treatment -- a ramp to the
        # next harvest, a forward stream of the harvests after it, and the
        # water+fertilise doubling -- plus a gate so nothing that cannot ripen
        # before the bell is credited at all.
        self.phi_crop_streams = bool(phi_crop_streams)
        self.phi_crop_oneshot_max = bool(phi_crop_oneshot_max)
        self.phi_crop_recur_max = bool(phi_crop_recur_max)
        self.phi_first_cycle_fix = bool(phi_first_cycle_fix)
        self.phi_goods_only = bool(phi_goods_only)
        # Value animals ONLY by their forward output -- no purchase price in
        # phi. Makes buying a flat -price on every day, which is the honest
        # number, and needs no terminal close-out because every animal stream
        # is horizon-gated and reaches zero at the bell on its own.
        self.phi_animal_produce_only = bool(phi_animal_produce_only)
        # Same rule for crops: no seed price and no standing-plant cost basis
        # in phi, only the harvests the crop will actually deliver.
        self.phi_crop_produce_only = bool(phi_crop_produce_only)
        # drop non-money phi on the final step instead of melting all season
        self.phi_terminal_zero = bool(phi_terminal_zero)
        # Reference-state starts: a fraction of episodes begin from a REAL
        # mid-game position recorded from the top reference agents (83-84k
        # bankers), instead of an empty farm. Same purpose as the synthetic
        # endowment but with states we did not have to invent — the critic
        # learns what a good farm is worth from actual good farms, so the
        # actions that build one finally get positive advantage.
        # The bank is produced offline by scripts/extract_ref_states.py.
        # phi_liquid: value stock at realisable proceeds instead of
        # units x current quote (see _phi). Default off so running chains
        # keep the reward they started with.
        self.phi_liquid = bool(phi_liquid)
        self.ref_state_frac = float(ref_state_frac)
        self.ref_state_bank_path = ref_state_bank
        self.ref_bank = None          # loaded after self.device is set
        self.N = n_envs
        self.rows = 2 * n_envs
        self.device = torch.device(device)
        if self.ref_state_bank_path and self.ref_state_frac > 0:
            _b = torch.load(self.ref_state_bank_path, map_location="cpu")
            self.ref_bank = {k: v.to(self.device) for k, v in _b.items()}
            self.n_ref = next(iter(self.ref_bank.values())).shape[0]
            print(f"ref-state bank: {self.n_ref} states "
                  f"(frac {self.ref_state_frac})", flush=True)
        self.reward_mode = reward_mode
        self.episode_steps = episode_steps
        self.shed_capacity = shed_capacity
        self.weed_chance = weed_chance
        self.starting_money = float(starting_money)
        self.event_source = event_source
        self.gen = torch.Generator(device=self.device)
        self.gen.manual_seed(seed)
        self._assert_supported_config()
        self._init_constants()
        # clock as device tensors: compiled graphs must not guard on python
        # values (30 days x 9 slots = recompile storm), and a CUDA-graph
        # capture would freeze them into constants.
        # _clock = [t, day, hour, sin(2pi*hour/24), cos(...), turns_remaining]
        # per-env local clocks (identical values in synced mode). Staggering
        # offsets are WHOLE DAYS (24k), so hour-of-day stays global: the
        # day-boundary cadence, town gates and the static kernel schedule all
        # survive. Episode period is padded 719 -> 720 (one idle step after
        # terminal) so phase never drifts; every terminal lands at global
        # phase 22 with exactly one group (1/30 of envs) finishing.
        self.stagger = stagger
        self.ep_off = (24 * (torch.arange(self.N, device=self.device) % 30)
                       if stagger else
                       torch.zeros(self.N, dtype=torch.long, device=self.device))
        # An env is reset TWICE at an episode boundary (terminal, then the idle
        # pad that undoes the midnight a fresh env would absorb). Only the
        # second draw survives, so an honest-clock load has to be able to undo
        # the first pass's offset shift instead of compounding it.
        self._ep_off_pre = self.ep_off.clone()
        self._ref_load_t = torch.full((self.N,), -1, dtype=torch.long,
                                      device=self.device)
        self._idle = torch.zeros(self.N, dtype=torch.bool, device=self.device)
        self._day_t = torch.zeros(self.N, dtype=torch.long, device=self.device)
        self._step_t = torch.zeros(self.N, dtype=torch.long, device=self.device)
        # [shop_consume, center_consume] 0/1 gates for this turn
        self._gate = torch.zeros(2, dtype=torch.long, device=self.device)
        self._clock = torch.zeros(self.N, 6, dtype=torch.float32, device=self.device)
        # symlog gap potential state (see margin_econ_symlog above)
        self._gap_pot_prev = torch.zeros(self.N, dtype=torch.float32,
                                         device=self.device)
        # per-seat own-wealth potential symlog((phi-3000)/1000): the beta
        # shared-fate term, compressed like the gap. Range-difference defense
        # (hoard vs bank spans ~4.6*beta at ANY scale) survives compression;
        # bounded targets and scale-free beta don't, under raw.
        self._own_pot_prev = torch.zeros(self.N, P, dtype=torch.float32,
                                         device=self.device)
        self.static_buffers = static_buffers
        self._obs_buf = None
        self._mask_buf = None
        # compile_step: compile the market phase's resolvers as SEPARATE small
        # graphs (needs market_mode="static": sync-free, fixed schedule).
        # Compiling _step_core wholesale traces to a 10k+ op graph that
        # inductor chews on for 20+ minutes (measured, never finished);
        # method-level graphs (~1k ops total) compile in minutes and capture
        # the same launch reduction — the 16-round lockstep is ~90% of it.
        # env_graphs: whole-turn CUDA graph replay (call capture_step_graphs()
        # after construction). Needs the EAGER static path — manual capture
        # and inductor-compiled regions don't mix — and static buffers.
        self.env_graphs = env_graphs and market_mode == "static" \
            and self.device.type == "cuda" and not stagger
        if self.env_graphs:
            self.static_buffers = static_buffers = True
            compile_step = compile_unit = compile_obs = False
        self._g1 = self._g2 = None
        self._rew_buf = torch.zeros(self.N, P, dtype=torch.float32, device=self.device)
        self._dones_false = torch.zeros(self.rows, dtype=torch.bool, device=self.device)
        if compile_step and market_mode == "static" and self._compile_works():
            # three compile units per turn (unit phase, order grounding, one
            # per market index): inner resolvers inline into the index graph.
            # ~12 compiled dispatches/turn instead of ~1000 eager launches.
            self._unit_phase = torch.compile(self._unit_phase)
            self._compile_orders = torch.compile(self._compile_orders)
            self._market_index_static = torch.compile(self._market_index_static)
            compile_unit = False          # subsumed by the _unit_phase graph
        if compile_unit and self._compile_works():
            self._apply_unit = torch.compile(self._apply_unit)
        elif not compile_step:
            compile_obs = False           # same backend; don't retry per-encoder
        self._compile_obs = compile_obs
        self._enc_fn = None
        self._graph = None                    # optional whole-step CUDA graph
        self._graph_actions = None
        # opp_sell_feat=False keeps the buffer (the tracker still needs
        # the per-step volume for opp_est) but stops it reaching the
        # network: reader channel 8 is then the constant zero it was
        # before 2026-09-15, which is what l99_h64 trained against.
        self.opp_sell_feat = bool(opp_sell_feat)
        # track_visible_cap=False restores the tracker as it was before the
        # floor/midnight outflow cap (2026-09-13), for A/B against it
        self.track_visible_cap = bool(track_visible_cap)
        self.mask_shed_room = bool(mask_shed_room)
        self.legality_masks = bool(legality_masks)
        self.reset()

    # ------------------------------------------------------------- constants

    # Engine config values this vectorized env bakes in as literals (grid
    # geometry, day length, town cadence, market equilibrium). The official
    # engine exposes all of them as knobs; encoding a different value here
    # would corrupt state silently, so assert instead. Raising any of these
    # limits means editing the corresponding literals, not just the config.
    ASSUMED = dict(turns_per_day=24, board_size=10, shop_sell_interval=4,
                   center_sell_interval=24, shop_unlock_interval=3,
                   max_shop_instances=8, market_i0=10_000)

    def _assert_supported_config(self):
        from ..constants import DEFAULT_CONFIG, MARKET_PARAMS, MAX_SHOP_INSTANCES
        a = self.ASSUMED
        cfg_checks = [
            ("turnsPerDay", a["turns_per_day"]),
            ("boardSize", a["board_size"]),
            ("townShopSellInterval", a["shop_sell_interval"]),
            ("townCenterSellInterval", a["center_sell_interval"]),
            ("townShopUnlockInterval", a["shop_unlock_interval"]),
        ]
        for key, expected in cfg_checks:
            got = DEFAULT_CONFIG[key]
            assert got == expected, (
                f"TorchVecEnv hardcodes {key}={expected} but the engine default "
                f"is {got}; the literals in step()/_sync_clock()/_end_of_day() "
                f"must be updated together")
        assert MAX_SHOP_INSTANCES == a["max_shop_instances"], \
            "shop-count normalization and the unlock cap assume 8 instances"
        i0s = {p["I0"] for p in MARKET_PARAMS.values()}
        assert i0s == {a["market_i0"]}, \
            f"price math assumes a single shared I0={a['market_i0']}, got {i0s}"
        # NOTE: shed_capacity vs spec.SELL_MAX is deliberately NOT asserted
        # here. The parity driver runs an oversized shed on purpose (it side-
        # steps the documented item-order divergence on overflow) and never
        # samples from the sell head. Policies are the ones that need the
        # bound, so it is checked where actions are produced instead.

    def _init_constants(self):
        d = self.device
        f64 = lambda v: torch.tensor(v, dtype=torch.float64, device=d)
        i64 = lambda v: torch.tensor(v, dtype=torch.long, device=d)
        cl, al = spec.CROP_LIST, spec.ANIMAL_LIST
        self.c_seed = i64([CROPS[c]["seed"] for c in cl])
        self.c_first = i64([CROPS[c]["first_yield_day"] for c in cl])
        self.c_myd = i64([CROPS[c]["max_yield_day"] for c in cl])
        self.c_int = i64([max(1, CROPS[c]["interval"]) for c in cl])
        self.c_maxy = i64([CROPS[c]["max_yield"] for c in cl])
        self.c_ongoing = torch.tensor([CROPS[c]["ongoing"] for c in cl], device=d)
        self.c_window = (self.c_myd + 1) // 2
        self.a_cost = i64([ANIMALS[a]["cost"] for a in al])
        self.a_first = i64([ANIMALS[a]["first_yield_day"] for a in al])
        self.a_int = i64([ANIMALS[a]["interval"] for a in al])
        self.a_maxheld = i64([ANIMALS[a]["max_held"] for a in al])
        self.a_prod = i64([PRODUCTS.index(ANIMALS[a]["product"]) for a in al])
        self.a_kind = i64([K_COOP if ANIMALS[a]["structure"] == "COOP" else K_PASTURE for a in al])
        self.m_base = f64([MARKET_PARAMS[p]["base"] for p in PRODUCTS])
        self.m_T = f64([MARKET_PARAMS[p]["T"] for p in PRODUCTS])

        def amp(side):
            out = []
            for p in PRODUCTS:
                mp = MARKET_PARAMS[p]
                base, T = mp["base"], mp["T"]
                f, tg = mp[f"{side}_func"], mp[f"{side}_target"]
                import math
                shape = {"linear": T, "sq": T * T, "sqrt": math.sqrt(T),
                         "log": math.log(1 + T), "log10": math.log10(1 + T),
                         "hinge": 1.0}[f]          # f(T) == 1 by construction
                out.append(tg * base / shape)
            return f64(out)
        self.m_bamp, self.m_aamp = amp("below"), amp("above")
        self.m_bfunc = i64([FUNC_ID[MARKET_PARAMS[p]["below_func"]] for p in PRODUCTS])
        self.m_afunc = i64([FUNC_ID[MARKET_PARAMS[p]["above_func"]] for p in PRODUCTS])
        shop_names = sorted(SHOPS)
        S = torch.zeros(len(shop_names), NP, dtype=torch.long, device=d)
        for i, s in enumerate(shop_names):
            mult = 2 if len(SHOPS[s]) == 1 else 1
            for prod in SHOPS[s]:
                S[i, PRODUCTS.index(prod)] = mult
        self.shop_demand = S
        self.center_demand = i64([0 if p == "FERTILIZER" else 1 for p in PRODUCTS])
        # crop/animal -> produced product index (obs v3 tracker)
        self._crop2p = i64([PRODUCTS.index(c) for c in CROPS])
        self._anim2p = i64([PRODUCTS.index(x) for x in ("EGG", "MILK", "WOOL")])
        self.quad_idx = i64(_quad_order_idx())                    # [G]
        # constant obs vectors, built ONCE: python-scalar/list setitem does a
        # pageable H2D copy, which is illegal inside CUDA-graph capture
        self.buyable_vec = torch.zeros(NP, device=d)
        self.buyable_vec[WHEAT] = 1.0
        self.buyable_vec[FERT] = 1.0
        self.seedcost_vec = torch.zeros(NP, device=d)
        self.seedcost_vec[:NC] = self.c_seed.float() / 100.0   # max seed cost 100
        self.fib = i64(_FIB)
        self.land_prices = i64(LAND_PRICES)
        # cumulative land value by owned quads (1..4): 0, 1k, 3k, 7k — used
        # by _phi when value_land is on (buying land = neutral wealth swap
        # instead of a full-price wealth LOSS, which every dense objective
        # historically charged: quadrants were the one asset phi ignored)
        self.land_value = torch.tensor(
            [0, 0, LAND_PRICES[0], LAND_PRICES[0] + LAND_PRICES[1],
             LAND_PRICES[0] + LAND_PRICES[1] + LAND_PRICES[2]],
            dtype=torch.float64, device=d)
        self.shed_tiles = i64(SHED_TILES)
        self.is_shed_tile = torch.zeros(G, dtype=torch.bool, device=d)
        self.is_shed_tile[SHED_TILES] = True
        # ---- closed-form market tables (market_mode="fast") ----
        # price is a pure function of integer inventory, so per-unit walks
        # collapse into prefix-sum lookups. Grid covers every reachable
        # inventory level; paths are clamped + range-asserted in debug.
        self.tab_lo = 10_000 - 12_000              # inventory of grid index 0
        Gt = 24_001                                # grid size
        grid_inv = torch.arange(self.tab_lo, self.tab_lo + Gt, device=d) \
            .view(1, Gt).expand(NP, Gt)
        prod_idx = torch.arange(NP, device=d).view(NP, 1).expand(NP, Gt)
        self.price_tab = self._price_of(prod_idx.reshape(-1, 1),
                                        grid_inv.reshape(-1, 1)).view(NP, Gt)
        t64 = self.price_tab.to(torch.float64)
        # S[p, m] = sum of tab[p, :m]  (exclusive prefix)
        self.S1 = torch.zeros(NP, Gt + 1, dtype=torch.float64, device=d)
        self.S1[:, 1:] = t64.cumsum(-1)
        # stride-2 prefixes: E[p, par, m] = sum of tab[p, par + 2i] for i < m
        half = (Gt + 1) // 2
        self.S2 = torch.zeros(NP, 2, half + 1, dtype=torch.float64, device=d)
        for par in (0, 1):
            ent = t64[:, par::2]
            self.S2[:, par, 1:ent.shape[1] + 1] = ent.cumsum(-1)
        # first grid index at/after which price == floor (sells stop adding
        # inventory there); Gt if the floor is never reached
        at_floor = self.price_tab <= 1
        self.floor_idx = torch.where(
            at_floor.any(-1),
            at_floor.float().argmax(-1).to(torch.long),
            torch.full((NP,), Gt, dtype=torch.long, device=d))
        self._tab_hi = self.tab_lo + Gt - 1        # for range checking

    # ----------------------------------------------------------------- state

    def reset(self):
        N, d = self.N, self.device
        if hasattr(self, "kind"):
            # in-place re-init: state tensor STORAGE must stay stable — the
            # env_graphs capture and compiled paths hold pointers into it
            self._reset_envs(torch.ones(N, dtype=torch.bool, device=d))
            self.t = 0
            self._sync_clock()
            return self._observe()
        z = lambda *s, dt=torch.long: torch.zeros(*s, dtype=dt, device=d)
        self.kind = z(N, P, G); self.kind[:] = K_LOCKED
        self.kind[:, :, self.quad_idx == 0] = K_EMPTY
        self.crop = z(N, P, G)
        self.animal = z(N, P, G)
        self.day0 = z(N, P, G)
        self.yieldu = z(N, P, G)
        self.tended = z(N, P, G, dt=torch.bool)
        self.cared = z(N, P, G, dt=torch.bool)
        self.consec = z(N, P, G)
        self.fert_until = z(N, P, G); self.fert_until[:] = -1
        self.fert_avail = z(N, P, G, dt=torch.bool)
        self.bonus = z(N, P, G)
        self.lifespan = z(N, P, G); self.lifespan[:] = -1
        self.money = torch.full((N, P), self.starting_money, dtype=torch.float64, device=d)
        self.pos = z(N, P, U); self.pos[:] = -1; self.pos[:, :, 0] = SPAWN_TILE
        self.n_hands = z(N, P)
        self.hires_today = z(N, P)
        self.quads = z(N, P); self.quads[:] = 1
        self.shed = z(N, P, NI)
        self.seeds = z(N, P, NC)
        self.uinv = z(N, P, U, NI)
        self.minv = z(N, NP); self.minv[:] = 10_000
        self.shops = z(N, len(SHOPS))
        self.t = 0
        self._sync_clock()
        self._prev_money = self.money.clone()
        self._phi_prev = self.money.clone()          # econ shaping potential
        # behavioral stats (reset per episode): harvested units, executed sell
        # revenue, successful plants — money alone cannot distinguish income
        # from unspent capital (the do-nothing attractor lesson)
        self.stat_harvest = z(N, P)
        self.stat_sell_rev = z(N, P)
        self.stat_sell_units = z(N, P)
        self.stat_plants = z(N, P)
        self.stat_hires = z(N, P)
        # PEAK herd (placed animals alive at any step of the episode). The
        # terminal count undercounted by the endgame die-off: the policy
        # stops feeding once no delivery can be sold before the bell, so a
        # farm that ran 11 animals showed 3 at the last step (2026-09-09).
        self.stat_anim_peak = z(N, P)
        # ---- obs v3: opponent-holdings tracker + last-intent memory ----
        # opp_est[e, s] = seat s's PUBLIC-INFO estimate of seat 1-s's hidden
        # product holdings (shed + carried). Maintained by _track_public from
        # board deltas + the exact market ledger + visible consumption
        # (measured 64% recovery, wheat 87% -- scripts/infer_probe.py).
        # last_* remember the intention each unit acted on last turn, so the
        # policy can SEE its own in-flight action (54.5% of hand-turns
        # re-decide an intention it could not see; median overwrite 1 turn
        # after forming it).
        self.opp_est = torch.zeros(N, P, NP, dtype=torch.float32, device=d)
        # opp_sell[e, s] = seat s's decaying average of how fast seat 1-s has
        # been SELLING each product. _track_public already reconstructs their
        # per-step market volume exactly; until 2026-09-15 it summed that into
        # opp_est and threw the per-step value away, so the policy saw the
        # LEVEL ("they hold ~10 milk") and never the FLOW ("they just dumped
        # 8", "they sell every fourth hour") -- and the net is feed-forward,
        # so it cannot difference consecutive observations itself. Selling
        # into a shared book is a timing game; this is the timing signal.
        # Half-life ~6.6 steps, long enough to survive the gaps between their
        # sales, short enough to decay within a day.
        self.opp_sell = torch.zeros(N, P, NP, dtype=torch.float32, device=d)
        self.opp_sell_decay = 0.9
        self.last_gate = z(N, P, U)
        self.last_verb = z(N, P, U)
        self.last_target = z(N, P, U)
        self.last_streak = z(N, P, U)
        self._pub_prev = None                 # lazy snapshot for the tracker
        self._track_reset = torch.ones(N, dtype=torch.bool, device=d)
        return self._observe()

    def _reset_envs(self, mask):
        """Re-init the envs where mask [N] is True (auto-reset)."""
        if not mask.any():
            return
        m = mask
        self.kind[m] = K_LOCKED
        self.kind[m][:, :, :] = torch.where(
            (self.quad_idx == 0).expand(int(m.sum()), P, G),
            torch.full_like(self.kind[m], K_EMPTY), torch.full_like(self.kind[m], K_LOCKED))
        # simpler explicit form (advanced indexing above copies; do it directly):
        idx = torch.nonzero(m, as_tuple=True)[0]
        for field, val in (("crop", 0), ("animal", 0), ("day0", 0), ("yieldu", 0),
                           ("consec", 0), ("bonus", 0)):
            getattr(self, field)[idx] = val
        self.kind[idx] = K_LOCKED
        self.kind[idx.unsqueeze(1), torch.arange(P, device=self.device).unsqueeze(0)] \
            .index_fill_(0, torch.tensor([], dtype=torch.long, device=self.device), 0)
        self.kind[idx] = torch.where(
            (self.quad_idx == 0).view(1, 1, G).expand(len(idx), P, G),
            torch.tensor(K_EMPTY, device=self.device),
            torch.tensor(K_LOCKED, device=self.device))
        self.tended[idx] = False
        self.cared[idx] = False
        self.fert_until[idx] = -1
        self.fert_avail[idx] = False
        self.lifespan[idx] = -1
        self.money[idx] = self.starting_money
        self.pos[idx] = -1
        self.pos[idx, :, 0] = SPAWN_TILE
        self.n_hands[idx] = 0
        self.hires_today[idx] = 0
        self.quads[idx] = 1
        self.shed[idx] = 0
        self.seeds[idx] = 0
        self.uinv[idx] = 0
        self.minv[idx] = 10_000
        self.shops[idx] = 0
        self._prev_money[idx] = self.starting_money
        self._phi_prev[idx] = self.starting_money
        self._gap_pot_prev[idx] = 0.0          # equal start money -> gap 0
        self._own_pot_prev[idx] = 0.0          # phi = starting money -> pot 0
        self.stat_harvest[idx] = 0
        self.stat_sell_rev[idx] = 0
        self.stat_sell_units[idx] = 0
        self.stat_plants[idx] = 0
        self.stat_hires[idx] = 0
        self.stat_anim_peak[idx] = 0
        self.opp_est[idx] = 0.0
        self.opp_sell[idx] = 0.0
        self.last_gate[idx] = 0
        self.last_verb[idx] = 0
        self.last_target[idx] = 0
        self.last_streak[idx] = 0
        self._track_reset[idx] = True     # no delta-update across the reset
        if self.ref_bank is not None:
            if "day" in self.ref_bank:
                # both passes of a boundary land on the same self.t, so that is
                # the flag for "this env already shifted at this instant"
                same = self._ref_load_t[idx] == self.t
                self.ep_off[idx] = torch.where(same, self._ep_off_pre[idx],
                                               self.ep_off[idx])
                self._ep_off_pre[idx] = self.ep_off[idx]
                self._ref_load_t[idx] = self.t
            self._apply_ref_states(idx)
        if self.start_endowment_frac > 0:
            self._apply_endowment(idx)

    def _apply_ref_states(self, idx):
        """Overwrite a random subset of freshly-reset envs with real recorded
        mid-game farms. Both seats come from the SAME recorded position, so
        the start stays symmetric and margin stats remain meaningful.
        Ages are restored via day0 = -age (the episode restarts at day 0)."""
        d, n = self.device, idx.numel()
        pick = torch.rand(n, generator=self.gen, device=d) < self.ref_state_frac
        if not bool(pick.any()):
            return
        e = idx[pick]
        ne = e.numel()
        sel = torch.randint(0, self.n_ref, (ne,), generator=self.gen, device=d)
        take = lambda k: self.ref_bank[k].index_select(0, sel)

        self.money[e] = take("money").to(self.money.dtype)
        self.quads[e] = take("quads").long()
        self.n_hands[e] = take("n_hands").long()
        self.hires_today[e] = take("hires_today").long()
        self.pos[e] = take("pos").long()
        self.shed[e] = take("shed").long()
        self.seeds[e] = take("seeds").long()
        self.uinv[e] = take("uinv").long()
        self.minv[e] = take("minv").long()
        self.shops[e] = take("shops").long()
        for k in ("kind", "crop", "animal", "yieldu", "consec", "bonus"):
            getattr(self, k)[e] = take(k).long()
        for k in ("tended", "cared", "fert_avail"):
            getattr(self, k)[e] = take(k).bool()
        # HONEST CLOCK. A bank that carries "day" gets the days it really had
        # left: a day-7 farm plays 23 more, not a fresh 30. Everything hangs
        # off ep_off -- _step_t and _day_t are derived from it at the top of
        # every step, and the terminal fires on it -- so shifting the offset
        # sets the clock, the phi horizon gates and the early terminal in one
        # move. WHOLE DAYS ONLY: the hour is global (market gates fire for all
        # envs at once), and an offset off the 24-grid would move the terminal
        # away from phase 22, the only place the terminal branch runs, so the
        # episode would never end. The recorded within-day hour is therefore
        # dropped -- the position loads at the start of its day, carrying the
        # tended/cared flags it had when recorded.
        # Banks without "day" (ref_states_v1) keep the original behaviour:
        # clock at 0, full season.
        honest = "day" in self.ref_bank
        if honest:
            if not self.stagger:
                raise RuntimeError(
                    "ref-state bank carries a clock but stagger is off: with "
                    "one shared clock a loaded position cannot keep its own "
                    "remaining days. Set stagger: true or use a bank without "
                    "a 'day' field.")
            day = take("day").long().clamp_(0, self.episode_steps // 24 - 1)
            # RELATIVE to the offset it already has, never to a stored base.
            # The terminal fires on absolute (step + ep_off), so the length of
            # the NEXT episode is the difference between the old offset and the
            # new one -- rebasing to a fixed origin would make the episode
            # after a loaded one short by exactly the previous shift. At a
            # terminal the env is always at the same phase, so adding the days
            # here yields 720 - 24*day every time, whatever came before.
            self.ep_off[e] = (self.ep_off[e] + 24 * day) % self.episode_steps
            # the derived clock is only refreshed at the top of the next step,
            # and _phi() below needs it now to gate horizons correctly
            lt = (self.t + self.ep_off[e]) % self.episode_steps
            self._step_t[e] = lt
            self._day_t[e] = lt // 24
            d_now = self._day_t[e].view(-1, 1, 1)
        else:
            day = None
            d_now = torch.zeros_like(self._day_t[e]).view(-1, 1, 1)
        # ages are stored relative, so absolute day0 follows from the clock
        # (a half-grown crop stays half-grown wherever the clock is set)
        self.day0[e] = d_now - take("age").long()
        fl = take("fert_left").long()                    # days of fert LEFT
        self.fert_until[e] = torch.where(fl >= 0, d_now + fl,
                                         torch.full_like(fl, -1))
        if "lifespan_left" in self.ref_bank:
            # absolute STEP of death, compared against _step_t -- so it has to
            # be re-based on the clock too, not copied raw
            ll = take("lifespan_left").long()
            self.lifespan[e] = torch.where(
                ll >= 0, self._step_t[e].view(-1, 1, 1) + ll,
                torch.full_like(ll, -1))
        else:
            self.lifespan[e] = take("lifespan").long()

        # tracker warm-start: a loaded mid-game position has no public
        # history, so seed the estimate with the loaded truth -- roughly what
        # a day-0 tracker would have accumulated by now, and deploy (which
        # always plays from day 0) really does have that history.
        hold = (self.shed[e][:, :, :NP]
                + self.uinv[e][:, :, :, :NP].sum(2)).float()
        self.opp_est[e, 0] = hold[:, 1]
        self.opp_est[e, 1] = hold[:, 0]

        # potentials must match the loaded state or step 1 pays a phantom jump
        phi_full = self._phi()
        self._prev_money[e] = self.money[e]
        self._phi_prev[e] = phi_full[e]
        if self.reward_mode == "margin_econ":
            gap_full = ((phi_full[:, 0] - phi_full[:, 1]) / 1000.0).float()
            self._gap_pot_prev[e] = self._gap_pot(gap_full)[e]
            own_full = ((self._own_base(phi_full) - self.starting_money)
                        / 1000.0).float()
            self._own_pot_prev[e] = self._own_pot_fn(own_full)[e]

    def _apply_endowment(self, idx):
        """Give a random subset of freshly-reset envs a head start: extra
        unlocked quadrants, placed+fed animals on matching structures, and
        wheat in the shed so they can keep feeding. Both seats get the SAME
        endowment (symmetry: an asymmetric start would hand one seat a free
        win and pollute the margin statistics)."""
        d, n = self.device, idx.numel()
        pick = torch.rand(n, generator=self.gen, device=d) < self.start_endowment_frac
        if not bool(pick.any()):
            return
        e = idx[pick]                                        # envs to endow
        ne = e.numel()

        # --- extra quadrants (same count for both seats) ---
        if self.start_endowment_quads > 0:
            k = torch.randint(0, self.start_endowment_quads + 1, (ne,),
                              generator=self.gen, device=d)
            self.quads[e] = (1 + k).unsqueeze(-1).expand(ne, P)
            # unlock every quadrant with order-index < quads
            qi = self.quad_idx.view(1, 1, G)                 # [1,1,G]
            unlocked = qi < self.quads[e].unsqueeze(-1)      # [ne,P,G]
            self.kind[e] = torch.where(unlocked & (self.kind[e] == K_LOCKED),
                                       torch.tensor(K_EMPTY, device=d),
                                       self.kind[e])

        # --- placed animals on their matching structure ---
        if self.start_endowment_animals > 0:
            na = torch.randint(0, self.start_endowment_animals + 1, (ne,),
                               generator=self.gen, device=d)          # [ne]
            empty = self.kind[e] == K_EMPTY                            # [ne,P,G]
            # rank empty tiles randomly per (env, seat); take the first na
            r = torch.rand(ne, P, G, generator=self.gen, device=d)
            r = torch.where(empty, r, torch.full_like(r, 2.0))
            order = r.argsort(dim=-1)                                  # [ne,P,G]
            rank = order.argsort(dim=-1)                               # tile -> rank
            take = empty & (rank < na.view(ne, 1, 1))
            atype = torch.randint(0, NA, (ne, P, G), generator=self.gen, device=d)
            kind_for = self.a_kind.gather(0, atype.reshape(-1)).reshape(ne, P, G)
            self.kind[e] = torch.where(take, kind_for, self.kind[e])
            self.animal[e] = torch.where(take, atype + 1, self.animal[e])
            self.day0[e] = torch.where(take, torch.zeros_like(self.day0[e]),
                                       self.day0[e])
            # fed+cared today so they are productive from turn 0 and the
            # policy sees the UPKEEP decision, not a dying animal
            self.tended[e] = torch.where(take, torch.ones_like(self.tended[e]),
                                         self.tended[e])
            self.cared[e] = torch.where(take, torch.ones_like(self.cared[e]),
                                        self.cared[e])

        # --- wheat in the shed: feeding requires carrying wheat ---
        # --- cash: the acquisition-teaching endowment (2026-08-25). Every
        # prior curriculum handed over states, supplies, or assets; none
        # ever posed BUYING as the affordable value-maximizing move (the
        # cash-timing trap: bare farms are broke exactly when an animal
        # would pay back). Extra day-0 money makes acquisition the live
        # decision. Symmetric both seats; potentials recomputed below.
        if self.start_endowment_money > 0:
            self.money[e] += self.start_endowment_money

        if self.start_endowment_wheat > 0:
            self.shed[e[:, None].expand(ne, P).reshape(-1),
                      torch.arange(P, device=d).repeat(ne),
                      WHEAT] = self.start_endowment_wheat

        # potentials must reflect the endowed state or the first step pays a
        # spurious jump (telescoping starts from what the env ACTUALLY is)
        # NOTE: _own_base ignores its argument for own_src="wealth" (returns
        # the full _phi_raw()), so compute on the FULL tensor and index after.
        phi_full = self._phi()
        self._phi_prev[e] = phi_full[e]
        if self.reward_mode == "margin_econ":
            gap_full = ((phi_full[:, 0] - phi_full[:, 1]) / 1000.0).float()
            self._gap_pot_prev[e] = self._gap_pot(gap_full)[e]
            own_full = ((self._own_base(phi_full) - self.starting_money)
                        / 1000.0).float()
            self._own_pot_prev[e] = self._own_pot_fn(own_full)[e]

    # ----------------------------------------------------------------- price

    def _shape(self, func_id, x, T):
        u = x / T
        hinge = u + HINGE_GAIN * (u - 1.0).clamp(min=0.0) ** 2
        out = torch.zeros_like(x)
        out = torch.where(func_id == 0, x, out)
        out = torch.where(func_id == 1, x * x, out)
        out = torch.where(func_id == 2, x.sqrt(), out)
        out = torch.where(func_id == 3, torch.log1p(x), out)
        out = torch.where(func_id == 4, torch.log10(1.0 + x), out)
        out = torch.where(func_id == 5, hinge, out)
        return out

    def prices(self, inv=None):
        """inv [..., NP] int -> price [..., NP] int64. Matches market_price()."""
        if inv is None:
            inv = self.minv
        dlt = (10_000 - inv).to(torch.float64)
        below = dlt > 0
        x = dlt.abs()
        pb = self.m_base + self.m_bamp * self._shape(self.m_bfunc.expand_as(inv), x, self.m_T)
        pa = self.m_base - self.m_aamp * self._shape(self.m_afunc.expand_as(inv), x, self.m_T)
        price = torch.where(below, pb, pa)
        return torch.round(price).clamp(min=1).to(torch.long)   # round: ties-to-even, like python

    # ------------------------------------------------------------ tile utils

    def _tget(self, field, pos):
        """field [N,P,G], pos [N,P] -> [N,P] (pos must be valid; caller masks)."""
        return field.gather(2, pos.clamp(min=0).unsqueeze(-1)).squeeze(-1)

    def _tset(self, field, pos, value, mask):
        """Scatter value into field at pos where mask [N,P]."""
        cur = self._tget(field, pos)
        new = torch.where(mask, value if torch.is_tensor(value) else torch.full_like(cur, value), cur)
        field.scatter_(2, pos.clamp(min=0).unsqueeze(-1), new.unsqueeze(-1))

    def _clear_tile(self, pos, mask, new_kind=K_EMPTY):
        self._tset(self.kind, pos, new_kind, mask)
        for f in (self.crop, self.animal, self.day0, self.yieldu, self.consec, self.bonus):
            self._tset(f, pos, 0, mask)
        self._tset(self.fert_until, pos, -1, mask)
        self._tset(self.lifespan, pos, -1, mask)
        b = torch.zeros_like(mask)
        for f in (self.tended, self.cared, self.fert_avail):
            self._tset(f, pos, b, mask)

    # ------------------------------------------------------------------ step

    def step(self, actions, events=None):
        """actions: dict of [2N, ...] long tensors (head-native). events: optional
        {"weeds": [N,P,G] bool, "shop": [N] long (-1 = none)} consumed at day end."""
        N, d = self.N, self.device
        step = self.t
        # obs v3: remember each unit's intention (gate, verb, target) so the
        # NEXT observation can show the policy what it is already doing. The
        # native v2 keys ride along beside the translated ones; v1 callers
        # (parity harness) do not send them and simply keep zeros.
        if "unit_gate" in actions:
            g = actions["unit_gate"].view(N, P, U).long()
            vb = actions["unit_verb"].view(N, P, U).long()
            tg = actions["unit_target"].view(N, P, U).long()
            same = ((g > 0) & (self.last_gate > 0) & (vb == self.last_verb)
                    & (tg == self.last_target))
            self.last_streak = torch.where(same, self.last_streak + 1,
                                           (g > 0).long())
            self.last_gate, self.last_verb, self.last_target = g, vb, tg
        # graphed fast path: two replays per turn. Day-boundary turns (RNG,
        # different kernel schedule) and the terminal turn stay eager.
        # (env_graphs is incompatible with stagger: terminals then occur on a
        # per-group schedule inside otherwise-graphable turns.)
        if (self._g1 is not None and not self.stagger and (step + 1) % 24 != 0
                and step < self.episode_steps - 2):
            for k, v in self._graph_actions.items():
                v.copy_(actions[k])
            self._g1.replay()                       # _step_core @ clock t
            self.t = step + 1
            self._sync_clock()                      # tiny H2D fills
            self._g2.replay()                       # rewards + obs @ clock t+1
            return (self._obs_buf, self._mask_buf,
                    self._rew_buf.view(self.rows), self._dones_false, None)
        self._step_core(actions)
        # ---- end of day (python-side; excluded from graph capture). Global
        # cadence in BOTH modes: stagger offsets are whole days, so every env
        # is at its own day boundary simultaneously. ----
        if (step + 1) % 24 == 0:
            self._end_of_day(self._day_t, events)
            if self.stagger:
                # idle (freshly reset) envs must not accrue day effects
                # (weeds on an empty board, a shop unlock): re-init them
                self._reset_envs(self._idle)
        return self._finish_step(step, events)

    def _step_core(self, actions):
        """Grounding -> unit phase -> market -> town -> decay.

        Contains no python-scalar control flow and no host syncs (with
        market_mode="static"), so it can be captured as a CUDA graph.
        """
        N, d = self.N, self.device
        a = {k: v.view(N, P, *v.shape[1:]) for k, v in actions.items()}
        if self.stagger:
            # idle envs (fresh, waiting out the pad step) act as no-ops: the
            # policy's sampled actions for them are overridden, their state
            # stays frozen and their reward is exactly 0
            idle = self._idle.view(N, 1)
            a = {k: torch.where(idle.view(N, 1, *([1] * (v.dim() - 2))),
                                torch.full_like(v, spec.OP_PASS) if k == "unit_op"
                                else torch.zeros_like(v), v)
                 for k, v in a.items()}

        # ---- grounding from PRE-step state (like spec.ground_actions) ----
        otype, oitem, oqty = self._compile_orders(a)

        # ---- unit phase (PLANT deconfliction + slot-sequential ops) ----
        self._unit_phase(a)

        # ---- market ----
        self._process_market(otype, oitem, oqty)

        # ---- town (gated by device flags: no python branch on step) ----
        # integer matmul is unsupported on CUDA; float round-trip is exact
        # here (counts <= 8, demand <= 2)
        alive = (~self._idle).view(N, 1).long()   # idle envs skip town ticks
        self.minv -= ((self.shops.float() @ self.shop_demand.float()).long()
                      * self._gate[0] * alive)
        self.minv -= self.center_demand * self._gate[1] * alive

        # ---- decay ----
        st = self._step_t.view(-1, 1, 1)      # per-env local step vs [N,P,G]
        dmask = (self.kind == K_PLANT) & (self.lifespan >= 0) & (st >= self.lifespan)             & ((st - self.lifespan) % 2 == 0)
        self.yieldu -= dmask.long()          # in-place: graph-stable storage
        to_weed = dmask & (self.yieldu <= 0)
        self._weed_tiles(to_weed)

    def _post_step_tensors(self):
        """Non-terminal rewards + obs/mask encode, all into stable buffers.

        This is the G2 CUDA-graph capture region (fix #4): every per-turn
        tensor op after _step_core lives here so a graphed turn is exactly
        two replays. The eager path calls it too — one code path.
        """
        # potential-based: terminal potential = money only, so the episode
        # sum equals (final money - 3000) / 1000 exactly
        phi_now = self._phi()
        r = ((phi_now - self._phi_prev) / 1000.0).to(torch.float32)
        self._phi_prev.copy_(phi_now)      # copy_, not rebind: graph-stable
        # gap potential (zero-sum) + optional shared-fate own term
        if self.margin_econ_symlog:
            gap = ((phi_now[:, 0] - phi_now[:, 1]) / 1000.0).to(torch.float32)
            pot = self._gap_pot(gap)
            r0 = pot - self._gap_pot_prev
            self._gap_pot_prev.copy_(pot)
            own = ((self._own_base(phi_now) - self.starting_money)
                   / 1000.0).to(torch.float32)
            opot = self._own_pot_fn(own)
            r_own = opot - self._own_pot_prev
            self._own_pot_prev.copy_(opot)
            r = self.margin_econ_gap_coef * torch.stack([r0, -r0], dim=1) \
                + self.margin_econ_beta * r_own
        else:
            r = self.margin_econ_gap_coef * (r - r.flip(1)) \
                + self.margin_econ_beta * r
        self._prev_money.copy_(self.money)
        self._rew_buf.copy_(r)
        return self._observe()

    def _finish_step(self, step, events):
        N, d = self.N, self.device
        torch.maximum(self.stat_anim_peak, (self.animal > 0).sum(-1),
                      out=self.stat_anim_peak)
        self.t = step + 1
        self._sync_clock()

        if self.stagger:
            return self._finish_step_staggered(step)

        done = step >= self.episode_steps - 2
        if not done:
            obs, masks = self._post_step_tensors()
            return (obs, masks, self._rew_buf.view(self.rows),
                    self._dones_false, None)

        # ---- terminal: rewards + win bonus + infos + auto-reset (eager) ----
        rewards = torch.zeros(N, P, dtype=torch.float32, device=d)
        phi_now = self.money.clone()       # terminal potential = money only
        rewards = ((phi_now - self._phi_prev) / 1000.0).to(torch.float32)
        self._phi_prev.copy_(phi_now)
        if self.margin_econ_symlog:
            gap = ((phi_now[:, 0] - phi_now[:, 1]) / 1000.0).to(torch.float32)
            pot = self._gap_pot(gap)
            r0 = pot - self._gap_pot_prev
            self._gap_pot_prev.copy_(pot)
            all_term = torch.ones(N, dtype=torch.bool, device=d)
            own = ((self._own_base(phi_now, terminal=all_term)
                    - self.starting_money)
                   / 1000.0).to(torch.float32)
            opot = self._own_pot_fn(own)
            r_own = opot - self._own_pot_prev
            self._own_pot_prev.copy_(opot)
            rewards = self.margin_econ_gap_coef * torch.stack([r0, -r0], dim=1) \
                + self.margin_econ_beta * r_own
        else:
            rewards = self.margin_econ_gap_coef * (rewards - rewards.flip(1)) \
                + self.margin_econ_beta * rewards
        self._prev_money.copy_(self.money)
        infos = None
        if done:
            m0, m1 = self.money[:, 0], self.money[:, 1]
            r0 = (torch.sign(m0 - m1).to(torch.float32)
                  * self.margin_econ_sign_coef)
            rewards[:, 0] += r0
            rewards[:, 1] -= r0
            infos = {"money": self.money.clone(),
                     "margin": (m0 - m1).clone(),
                     "winner": torch.where(m0 > m1, 0, torch.where(m1 > m0, 1, -1)),
                     "harvested": self.stat_harvest.clone(),
                     # capacity: what the reference agents have and we never
                     # build (13-14 placed animals, 3 quadrants)
                     "animals": self.stat_anim_peak.clone(),   # peak herd
                     "quads": self.quads.clone(),
                     "sell_revenue": self.stat_sell_rev.clone(),
                     "sell_units": self.stat_sell_units.clone(),
                     "plants": self.stat_plants.clone(),
                     "hires": self.stat_hires.clone()}
            self._reset_envs(torch.ones(N, dtype=torch.bool, device=d))
            self.t = 0
            self._sync_clock()
        dones = torch.full((self.rows,), done, dtype=torch.bool, device=d)
        obs, masks = self._observe()
        return obs, masks, rewards.view(self.rows), dones, infos

    def _finish_step_staggered(self, step):
        """Per-group terminals. Day-multiple offsets put every terminal at
        global phase 22 (exactly one group, 1/30 of envs, finishes), so the
        schedule is python-static — no host sync decides the branch."""
        N, d = self.N, self.device
        if step % 24 != 22:                            # python-static: no terminals
            obs, masks = self._post_step_tensors()
            return (obs, masks, self._rew_buf.view(self.rows),
                    self._dones_false, None)

        done_mask = ((step + self.ep_off) % 720) == 718            # [N]
        dm = done_mask.view(N, 1)
        # finished envs: terminal potential = money only (telescoping)
        phi_now = torch.where(dm, self.money, self._phi())
        r = ((phi_now - self._phi_prev) / 1000.0).to(torch.float32)
        self._phi_prev.copy_(phi_now)
        if self.margin_econ_symlog:
            gap = ((phi_now[:, 0] - phi_now[:, 1]) / 1000.0).to(torch.float32)
            pot = self._gap_pot(gap)
            r0 = pot - self._gap_pot_prev
            self._gap_pot_prev.copy_(pot)
            own = ((self._own_base(phi_now, terminal=done_mask)
                    - self.starting_money)
                   / 1000.0).to(torch.float32)
            opot = self._own_pot_fn(own)
            r_own = opot - self._own_pot_prev
            self._own_pot_prev.copy_(opot)
            r = self.margin_econ_gap_coef * torch.stack([r0, -r0], dim=1) \
                + self.margin_econ_beta * r_own
        else:
            r = self.margin_econ_gap_coef * (r - r.flip(1)) \
                + self.margin_econ_beta * r
        self._prev_money.copy_(self.money)
        m0, m1 = self.money[:, 0], self.money[:, 1]
        r0 = ((torch.sign(m0 - m1) * self.margin_econ_sign_coef)
              .to(torch.float32) * done_mask.float())
        r[:, 0] += r0
        r[:, 1] -= r0
        idx = done_mask.nonzero(as_tuple=True)[0]      # one sync per 24 steps
        infos = {"env_idx": idx,
                 "money": self.money[idx].clone(),
                 "margin": (m0 - m1)[idx].clone(),
                 "winner": torch.where(m0[idx] > m1[idx], 0,
                                       torch.where(m1[idx] > m0[idx], 1, -1)),
                 "harvested": self.stat_harvest[idx].clone(),
                 "animals": self.stat_anim_peak[idx].clone(),   # peak herd
                 "quads": self.quads[idx].clone(),
                 "sell_revenue": self.stat_sell_rev[idx].clone(),
                 "sell_units": self.stat_sell_units[idx].clone(),
                 "plants": self.stat_plants[idx].clone(),
                 "hires": self.stat_hires[idx].clone()}
        self._reset_envs(done_mask)                    # in place; obs sees fresh
        self._rew_buf.copy_(r)
        dones = done_mask.repeat_interleave(2)         # rows = 2*env + seat
        obs, masks = self._observe()
        return obs, masks, self._rew_buf.view(self.rows), dones, infos

    # ------------------------------------------------------------ unit phase

    def _unit_phase(self, a):
        """PLANT downgrade + the 20-slot unit loop, one compile unit.

        PLANT downgrade replicates spec.ground_actions exactly: a sequential
        per-slot budget from pre-step seeds; the budget burns on every
        in-vocab PLANT attempt (even onto an invalid tile), and over-budget
        planters are downgraded to PASS. Compiling THIS method (loops unroll
        inside one graph) avoids the per-u specialization that made compiled
        _apply_unit blow dynamo's cache limit and fall back to eager.
        """
        d = self.device
        op = a["unit_op"].clone()                                # [N,P,U]
        active_u = torch.arange(U, device=d).view(1, 1, U) < (1 + self.n_hands).unsqueeze(-1)
        budget = self.seeds.clone()                              # [N,P,NC]
        for u in range(U):
            pm = (op[:, :, u] >= spec._PLANT0) & (op[:, :, u] < spec._PICKUP0) \
                & active_u[:, :, u]
            # no pm.any() early-out: host sync per slot + graph break
            c = (op[:, :, u] - spec._PLANT0).clamp(0, NC - 1)
            have = budget.gather(2, c.unsqueeze(-1)).squeeze(-1) > 0
            burn = pm & have
            budget.scatter_add_(2, c.unsqueeze(-1), -burn.long().unsqueeze(-1))
            op[:, :, u] = torch.where(pm & ~have,
                                      torch.full_like(op[:, :, u], spec.OP_PASS),
                                      op[:, :, u])
        for u in range(U):
            self._apply_unit(u, op[:, :, u], a["unit_qty"][:, :, u],
                             active_u[:, :, u], a["unit_target"][:, :, u])

    def _apply_unit(self, u, op, qty_choice, active, tgt_choice):
        N, d = self.N, self.device
        day = self._day_t.view(N, 1)          # per-env; broadcasts vs [N,P]
        pos = self.pos[:, :, u]
        x, y = pos % 10, pos // 10
        inv = self.uinv[:, :, u]                                  # [N,P,NI] (view)
        kind = self._tget(self.kind, pos)
        crop = self._tget(self.crop, pos)
        animal = self._tget(self.animal, pos)
        shed_adj = self.is_shed_tile.gather(0, pos.clamp(min=0).view(-1)).view(N, P) & (pos >= 0)
        n_arg = qty_choice.clamp(min=0)     # exact count; per-op logic clamps to available

        # moves (off-board = no-op)
        for mi, (dx, dy) in enumerate([(0, -1), (0, 1), (1, 0), (-1, 0)]):
            m = active & (op == mi)
            nx, ny = x + dx, y + dy
            ok = m & (nx >= 0) & (nx < 10) & (ny >= 0) & (ny < 10)
            self.pos[:, :, u] = torch.where(ok, ny * 10 + nx, self.pos[:, :, u])
        # GOTO: ONE step along the shortest path to the chosen tile. Movement
        # is bounded only by the board edges (verified: units cross LOCKED
        # tiles freely), so a greedy Manhattan step IS the shortest path — no
        # obstacle routing, and the deploy path reproduces the same step as a
        # plain directional order so the official engine sees nothing new.
        # BRANCHLESS: `if bool(m.any())` here is data-dependent control flow —
        # under torch.compile it graph-breaks and forces a host sync on EVERY
        # unit slot every turn (measured: 87k sps vs the baseline's 94-135k).
        # The `ok` mask already makes non-GOTO rows a no-op, so just compute it.
        m = active & (op == spec._GOTO)
        tgt = tgt_choice.clamp(0, spec.N_TILE_TOKENS - 1)
        tx, ty = tgt % 10, tgt // 10
        dy = (ty - y).clamp(-1, 1)
        dx = torch.where(ty == y, (tx - x).clamp(-1, 1), torch.zeros_like(x))
        nx, ny = x + dx, y + dy
        ok = m & (nx >= 0) & (nx < 10) & (ny >= 0) & (ny < 10)
        self.pos[:, :, u] = torch.where(ok, ny * 10 + nx, self.pos[:, :, u])
        pos = self.pos[:, :, u]
        kind = self._tget(self.kind, pos)
        crop = self._tget(self.crop, pos)
        animal = self._tget(self.animal, pos)
        shed_adj = self.is_shed_tile.gather(0, pos.clamp(min=0).view(-1)).view(N, P) & (pos >= 0)

        shed_total = self.shed.sum(-1)

        # DROP (op 5): dump entire inventory; overflow discarded. Closed form:
        # item i's take = min(inv_i, room - taken_by_items_before_i), fixed order.
        m = active & (op == 5) & shed_adj
        room0 = (self.shed_capacity - self.shed.sum(-1)).clamp(min=0)     # [N,P]
        cum_prev = inv.cumsum(-1) - inv                                    # exclusive prefix
        take = torch.minimum(inv, (room0.unsqueeze(-1) - cum_prev).clamp(min=0))
        take = torch.where(m.unsqueeze(-1), take.clamp(min=0), torch.zeros_like(take))
        self.shed += take
        inv.masked_fill_(m.unsqueeze(-1), 0)

        unlocked = kind != K_LOCKED
        is_plant = kind == K_PLANT
        is_animal = animal > 0
        ai = (animal - 1).clamp(0, NA - 1)

        # WATER (6)
        m = active & (op == 6) & is_plant & ~self._tget_b(self.tended, pos)
        self._tset(self.tended, pos, torch.ones_like(m), m)
        cc = crop.clamp(0, NC - 1).view(-1)
        age = day - self._tget(self.day0, pos)
        one_time = ~self.c_ongoing.gather(0, cc).view(N, P)
        ws = self.c_window.gather(0, cc).view(N, P)
        myd = self.c_myd.gather(0, cc).view(N, P)
        maxy = self.c_maxy.gather(0, cc).view(N, P)
        fert = self._tget(self.fert_until, pos) >= day
        add = torch.where(fert, 2, 1)
        bm = m & one_time & (age >= ws) & (age <= myd)
        newy = torch.minimum(maxy, self._tget(self.yieldu, pos) + add)
        self._tset(self.yieldu, pos, newy, bm)

        # HARVEST (7): crop/animal product routed by index (no per-item loops)
        yu = self._tget(self.yieldu, pos)
        first = self.c_first.gather(0, cc).view(N, P)
        hm_plant = active & (op == 7) & is_plant & (yu > 0) & (age >= first)
        hm_anim = active & (op == 7) & is_animal & (yu > 0)
        prod_item = torch.where(is_animal,
                                self.a_prod.gather(0, ai.view(-1)).view(N, P),
                                crop.clamp(0, NC - 1))
        hm = hm_plant | hm_anim
        inv.scatter_add_(2, prod_item.unsqueeze(-1),
                         torch.where(hm, yu, torch.zeros_like(yu)).unsqueeze(-1))
        self.stat_harvest += torch.where(hm, yu, torch.zeros_like(yu))
        self._tset(self.yieldu, pos, 0, hm)
        self._clear_tile(pos, hm_plant & one_time)

        # FERTILIZE (8)
        m = active & (op == 8) & is_plant & (inv[:, :, FERT] > 0)
        inv[:, :, FERT] -= m.long()
        cur = self._tget(self.fert_until, pos)
        self._tset(self.fert_until, pos, torch.maximum(cur, torch.full_like(cur, 0) + day + 2), m)

        # DIG (9): plant, weed, or empty structure (not locked, not empty, no animal)
        m = active & (op == 9) & unlocked & (kind != K_EMPTY) & ~is_animal
        self._clear_tile(pos, m)

        # BUILD_COOP (10) / BUILD_PASTURE (11)
        kind = self._tget(self.kind, pos)
        m = active & (op == 10) & (kind == K_EMPTY)
        self._tset(self.kind, pos, K_COOP, m)
        m = active & (op == 11) & (kind == K_EMPTY)
        self._tset(self.kind, pos, K_PASTURE, m)

        # FEED (12)
        m = active & (op == 12) & is_animal & ~self._tget_b(self.tended, pos) \
            & (inv[:, :, WHEAT] > 0)
        self._tset(self.tended, pos, torch.ones_like(m), m)
        inv[:, :, WHEAT] -= m.long()

        # COLLECT_FERTILIZER (13)
        m = active & (op == 13) & is_animal & self._tget_b(self.fert_avail, pos)
        self._tset(self.fert_avail, pos, torch.zeros_like(m), m)
        inv[:, :, FERT] += m.long()

        # CARE (14)
        m = active & (op == 14) & is_animal & ~self._tget_b(self.cared, pos)
        self._tset(self.cared, pos, torch.ones_like(m), m)

        # PLANT (15..19) — crop-indexed, loop-free
        c = (op - spec._PLANT0).clamp(0, NC - 1)
        kind = self._tget(self.kind, pos)
        seeds_c = self.seeds.gather(2, c.unsqueeze(-1)).squeeze(-1)
        m = active & (op >= spec._PLANT0) & (op < spec._PICKUP0) \
            & (kind == K_EMPTY) & (seeds_c > 0)
        self.stat_plants += m.long()
        self.seeds.scatter_add_(2, c.unsqueeze(-1), -m.long().unsqueeze(-1))
        ongoing_c = self.c_ongoing.gather(0, c.view(-1)).view(N, P)
        myd_c = self.c_myd.gather(0, c.view(-1)).view(N, P)
        self._tset(self.kind, pos, K_PLANT, m)
        self._tset(self.crop, pos, c, m)
        self._tset(self.day0, pos, day.expand_as(pos), m)
        self._tset(self.yieldu, pos, torch.where(ongoing_c, 0, 1), m)
        self._tset(self.lifespan, pos,
                   torch.where(ongoing_c, torch.full_like(pos, -1),
                               (day + myd_c + 1) * 24), m)
        self._tset(self.fert_until, pos, -1, m)
        self._tset(self.consec, pos, 1, m)
        z = torch.zeros_like(m)
        self._tset(self.tended, pos, z, m)
        self._tset(self.cared, pos, z, m)
        self._tset(self.fert_avail, pos, z, m)
        self._tset(self.bonus, pos, 0, m)

        # PICKUP (20..31) — item-indexed, loop-free
        item = (op - spec._PICKUP0).clamp(0, NI - 1)
        km = active & (op >= spec._PICKUP0) & (op < spec._PLACE0) & shed_adj
        shed_i = self.shed.gather(2, item.unsqueeze(-1)).squeeze(-1)
        take = torch.minimum(n_arg, shed_i)
        take = torch.where(km & (take > 0), take, torch.zeros_like(take))
        self.shed.scatter_add_(2, item.unsqueeze(-1), -take.unsqueeze(-1))
        inv.scatter_add_(2, item.unsqueeze(-1), take.unsqueeze(-1))

        # PLACE (32..43) — item-indexed, loop-free.
        # MUST be bounded above: PLACE was the last op family when this mask
        # was written as an open-ended >=, and appending GOTO (op 44) made
        # every GOTO also execute a phantom PLACE of item clamp(44-32)=11 =
        # SHEEP — depositing carried sheep at the shed / installing them on
        # pastures while the python engine just moved. Caught by parity
        # (seed 5, turn 20) after the harness itself was un-broken.
        item = (op - spec._PLACE0).clamp(0, NI - 1)
        lm = active & (op >= spec._PLACE0) & (op < spec._PLACE0 + NI)
        kind = self._tget(self.kind, pos)
        animal_now = self._tget(self.animal, pos)
        inv_i = inv.gather(2, item.unsqueeze(-1)).squeeze(-1)
        ak = (item - NP).clamp(0, NA - 1)
        want_kind = self.a_kind.gather(0, ak.view(-1)).view(N, P)
        pmk = lm & (item >= NP) & (kind == want_kind) & (animal_now == 0) & (inv_i > 0)
        inv.scatter_add_(2, item.unsqueeze(-1), -pmk.long().unsqueeze(-1))
        self._tset(self.animal, pos, ak + 1, pmk)
        self._tset(self.day0, pos, day.expand_as(pos), pmk)
        self._tset(self.yieldu, pos, 0, pmk)
        self._tset(self.consec, pos, 0, pmk)
        self._tset(self.bonus, pos, 0, pmk)
        z = torch.zeros_like(pmk)
        self._tset(self.tended, pos, z, pmk)
        self._tset(self.cared, pos, z, pmk)
        self._tset(self.fert_avail, pos, z, pmk)
        # shed-drop path (also the fallback when animal placement didn't match)
        inv_i = inv.gather(2, item.unsqueeze(-1)).squeeze(-1)
        sm = lm & ~pmk & shed_adj & (inv_i > 0)
        room = (self.shed_capacity - self.shed.sum(-1)).clamp(min=0)
        take = torch.minimum(torch.minimum(n_arg, inv_i), room)
        take = torch.where(sm & (take > 0), take, torch.zeros_like(take))
        inv.scatter_add_(2, item.unsqueeze(-1), -take.unsqueeze(-1))
        self.shed.scatter_add_(2, item.unsqueeze(-1), take.unsqueeze(-1))

    def _tget_b(self, field, pos):
        return field.gather(2, pos.clamp(min=0).unsqueeze(-1)).squeeze(-1)

    # ---------------------------------------------------------------- market

    def _compile_orders(self, a):
        """Head samples -> padded canonical order queue [N,P,10] (type,item,qty)."""
        N, d = self.N, self.device
        C = 32                                                   # candidate slots
        ctype = torch.zeros(N, P, C, dtype=torch.long, device=d)
        citem = torch.zeros(N, P, C, dtype=torch.long, device=d)
        cqty = torch.zeros(N, P, C, dtype=torch.long, device=d)

        stock = self.shed[:, :, :NP]
        counts = torch.minimum(a["sell"].clamp(min=0), stock)
        price = self.prices().unsqueeze(1)                       # [N,1,NP]
        revenue = counts * price
        # stable sort desc revenue (ties keep product order, like python list.sort)
        srt = torch.argsort(-revenue, dim=-1, stable=True)
        ctype[:, :, :NP] = torch.where(counts.gather(-1, srt) > 0, OT_SELL, OT_NONE)
        citem[:, :, :NP] = srt
        cqty[:, :, :NP] = counts.gather(-1, srt)
        # strategic candidates in slots 9.. — priority order (survival AND
        # execution) mirrors ground_actions: land, hires, animals, seeds, buys
        land_k = a["land"][:, :, 0]
        for l in range(spec.N_LAND - 1):
            ctype[:, :, 9 + l] = torch.where(land_k > l, OT_LAND, OT_NONE)
        hire_k = a["hire"][:, :, 0]
        for h in range(spec.N_HIRE - 1):
            ctype[:, :, 12 + h] = torch.where(hire_k > h, OT_HIRE, OT_NONE)
        for k in range(NA):
            amt = a["buy_animal"][:, :, k].clamp(min=0)
            ctype[:, :, 22 + k] = torch.where(amt > 0, OT_ANIM, OT_NONE)
            citem[:, :, 22 + k] = k
            cqty[:, :, 22 + k] = amt
        for c in range(NC):
            amt = a["buy_seed"][:, :, c].clamp(min=0)
            ctype[:, :, 25 + c] = torch.where(amt > 0, OT_SEED, OT_NONE)
            citem[:, :, 25 + c] = c
            cqty[:, :, 25 + c] = amt
        for b, item in enumerate((WHEAT, FERT)):
            amt = a["buy"][:, :, b].clamp(min=0)
            ctype[:, :, 30 + b] = torch.where(amt > 0, OT_BUYP, OT_NONE)
            citem[:, :, 30 + b] = item
            cqty[:, :, 30 + b] = amt

        # strategic orders get guaranteed slots (first 10 by priority); sells
        # fill the remaining room by revenue. Sells still execute first so
        # their revenue funds the purchases behind them (= ground_actions).
        valid = ctype != OT_NONE
        n_strat = valid[:, :, NP:].sum(-1, keepdim=True).clamp(max=10)
        sell_rank = valid[:, :, :NP].long().cumsum(-1) - 1
        keep_sell = valid[:, :, :NP] & (sell_rank < 10 - n_strat)
        strat_rank = valid[:, :, NP:].long().cumsum(-1) - 1
        keep = torch.cat([keep_sell, valid[:, :, NP:] & (strat_rank < 10)], -1)
        idx = keep.long().cumsum(-1) - 1
        # route dropped candidates to a scratch slot so their zeros can't
        # clobber real queue entries (scatter is last-write-wins)
        tgt = torch.where(keep, idx, torch.full_like(idx, 10))
        otype = torch.zeros(N, P, 11, dtype=torch.long, device=d)
        oitem = torch.zeros(N, P, 11, dtype=torch.long, device=d)
        oqty = torch.zeros(N, P, 11, dtype=torch.long, device=d)
        otype.scatter_(2, tgt, ctype)
        oitem.scatter_(2, tgt, citem)
        oqty.scatter_(2, tgt, cqty)
        return otype[:, :, :10], oitem[:, :, :10], oqty[:, :, :10]

    def _process_market(self, otype, oitem, oqty):
        """One batched precompute (2 host syncs/turn total) drives a fixed
        10-index loop; each index resolves via closed form ("fast") or the
        bounded unit-lockstep loop ("loop" / rare-case fallback).

        BUY_SEED/BUY_ANIMAL resolve in closed form ALWAYS and are excluded
        from the lockstep bound: exact-n order sizes (up to SEED_MAX) would
        otherwise drive hundreds of lockstep rounds whenever any env's
        sell/buy pair marks the index nasty (measured: 5s/turn at N=2048)."""
        if self.market_mode == "static":
            return self._process_market_static(otype, oitem, oqty)
        lock = (otype == OT_SELL) | (otype == OT_BUYP)
        rem = torch.where(lock, oqty, torch.zeros_like(oqty))
        max_iters = rem.amax(dim=(0, 1))                     # [10]
        atomic = ((otype == OT_HIRE) | (otype == OT_LAND)).any(0).any(0)
        fixed = ((otype == OT_SEED) | (otype == OT_ANIM)).any(0).any(0)
        # nasty = same-item pair of inventory-movers that isn't SELL+SELL
        # (SELL+BUY oscillates the floor; BUY+BUY aborts interleave) -> loop
        invmove = lock
        pair = invmove[:, 0] & invmove[:, 1] & (oitem[:, 0] == oitem[:, 1]) \
            & (oqty[:, 0] > 0) & (oqty[:, 1] > 0)
        both_sell = (otype[:, 0] == OT_SELL) & (otype[:, 1] == OT_SELL)
        nasty = (pair & ~both_sell).any(0)
        flags = torch.cat([max_iters, atomic.long(), nasty.long(),
                           fixed.long()]).tolist()
        max_iters, atomic = flags[:10], flags[10:20]
        nasty, fixed = flags[20:30], flags[30:40]

        # closed form has a fixed ~O(100)-kernel cost per index; the bounded
        # loop costs ~O(40)*iterations. Route by order size.
        FAST_MIN_ITERS = 12
        for i in range(10):
            ot, it, q = otype[:, :, i], oitem[:, :, i], oqty[:, :, i]
            if atomic[i]:
                self._atomic_index(ot)
            if fixed[i]:
                self._resolve_fixed_price(ot, it, q)
                ot = torch.where((ot == OT_SEED) | (ot == OT_ANIM),
                                 torch.zeros_like(ot), ot)          # consumed
            if max_iters[i] <= 0:
                continue
            if (self.market_mode == "fast" and not nasty[i]
                    and max_iters[i] >= FAST_MIN_ITERS):
                self._resolve_index_fast(ot, it, q)
            else:
                self._lockstep_index(ot, it, q, int(max_iters[i]))

    def _resolve_fixed_price(self, ot, it, q):
        """BUY_SEED / BUY_ANIMAL at one index, closed form (exact).

        Fixed prices and no shared state (seed pool and shed are private), so
        the engine's per-unit money/room stops are monotone: executed count =
        min(q, floor(money/price)[, shed room]). Cross-player interleave order
        is irrelevant — the orders interact with nothing."""
        sm = ot == OT_SEED
        pr = self.c_seed.gather(0, it.clamp(0, NC - 1).reshape(-1)).reshape_as(it)
        afford = (self.money / pr.to(self.money.dtype)).floor().long()
        n_ok = torch.minimum(q.clamp(min=0), afford.clamp(min=0)) * sm.long()
        self.money -= (n_ok * pr).to(self.money.dtype)
        self.seeds.scatter_add_(2, it.clamp(0, NC - 1).unsqueeze(-1),
                                n_ok.unsqueeze(-1))

        am = ot == OT_ANIM
        pr = self.a_cost.gather(0, it.clamp(0, NA - 1).reshape(-1)).reshape_as(it)
        afford = (self.money / pr.to(self.money.dtype)).floor().long()
        room = (self.shed_capacity - self.shed.sum(-1)).clamp(min=0)
        n_ok = torch.minimum(torch.minimum(q.clamp(min=0), afford.clamp(min=0)),
                             room) * am.long()
        self.money -= (n_ok * pr).to(self.money.dtype)
        self.shed[:, :, NP:].scatter_add_(2, it.clamp(0, NA - 1).unsqueeze(-1),
                                          n_ok.unsqueeze(-1))

    # rounds of lockstep run for the rare same-item pair cases in static mode.
    # Measured (bench_env_phase, S1 policy @200): nasty pairs are 0.31% of
    # env-orders with required depth p50=59, p90+=100 — 16 rounds already
    # truncated 94% of them, so the cap bought no fidelity while costing ~90%
    # of the market phase. 8 rounds: ~same fidelity (96% truncated), half the
    # lockstep cost. If denial play raises the nasty rate, the fix is a
    # closed-form two-player interleave resolver, not more rounds.
    STATIC_PAIR_ROUNDS = 8

    def _process_market_static(self, otype, oitem, oqty):
        """Sync-free, fixed-schedule market: every index runs atomic ops,
        a fixed number of lockstep rounds (covering same-item pairs the
        closed form excludes), then closed form for whatever remains.
        Same semantics, constant kernel schedule -> graph capturable."""
        invmove = (otype == OT_SELL) | (otype == OT_BUYP)
        pair = (invmove[:, 0] & invmove[:, 1] & (oitem[:, 0] == oitem[:, 1])
                & (oqty[:, 0] > 0) & (oqty[:, 1] > 0))            # [N, 10]
        both_sell = (otype[:, 0] == OT_SELL) & (otype[:, 1] == OT_SELL)
        nasty = pair & ~both_sell                                  # [N, 10]
        for i in range(10):
            self._market_index_static(otype[:, :, i], oitem[:, :, i],
                                      oqty[:, :, i], nasty[:, i].unsqueeze(-1))

    def _market_index_static(self, ot, it, q, n_i):
        """One market index, fixed schedule — the compile_step unit (one
        graph instead of four dispatches; inner methods inline)."""
        self._atomic_index(ot)
        self._resolve_fixed_price(ot, it, q)          # seeds/animals, closed form
        ot = torch.where((ot == OT_SEED) | (ot == OT_ANIM),
                         torch.zeros_like(ot), ot)                  # consumed
        # nasty envs (same-item cross-player pair with a buy involved):
        # EXACT closed-form joint phase — replaces the bounded lockstep
        # (which truncated 94% of nasty cases at 16 rounds and was ~90% of
        # the market phase cost). Leftovers merge into the fast path below,
        # whose caps reproduce the abort semantics exactly.
        q_left = self._resolve_pair_mixed(ot, it, q, n_i.squeeze(-1))
        q_f = torch.where(n_i, q_left, q)
        self._resolve_index_fast(ot, it, q_f)

    def _atomic_index(self, ot):
        N, d = self.N, self.device
        # atomic: HIRE / BUY_LAND (own-farm only -> both players at once).
        # Fully masked, no .any()/.nonzero() host syncs — this runs inside the
        # compile_step graph (the old python land-unlock loop was both a
        # per-turn sync and a dynamo hard-stop).
        hm = ot == OT_HIRE
        cost = self.fib.gather(0, self.hires_today.clamp(max=_FIB_MAX).view(-1)).view(N, P)
        ok = hm & (self.money >= cost.to(self.money.dtype))
        self.money -= torch.where(ok, cost.to(self.money.dtype),
                                  torch.zeros_like(self.money))
        self.hires_today += ok.long()
        self.stat_hires += ok.long()
        self._spawn_hands(ok)

        lm = ot == OT_LAND
        pi = (self.quads - 1).clamp(0, 2)
        cost = self.land_prices.gather(0, pi.view(-1)).view(N, P)
        ok = lm & (self.quads < 4) & (self.money >= cost.to(self.money.dtype))
        self.money -= torch.where(ok, cost.to(self.money.dtype),
                                  torch.zeros_like(self.money))
        # unlock quadrant #quads (pre-increment order idx) on ok farms
        sel = (self.quad_idx.view(1, 1, -1) == self.quads.unsqueeze(-1)) \
            & ok.unsqueeze(-1)
        self.kind.masked_fill_(sel & (self.kind == K_LOCKED), K_EMPTY)
        self.quads += ok.long()
    def _own_base(self, phi_now, terminal=None):
        """Base wealth measure for the beta own-potential, per own_src.
        All variants start at 0 potential (start money 3000, zero revenue)
        and telescope cleanly (per-env stat/pot resets are aligned).

        `terminal`: [N] bool mask of envs on their final step (None = no env
        is). On a terminal env the base is MONEY, whatever own_src says: the
        game scores unsold stock and land at zero, and a potential that
        differs from money at the bell is a reward for holding, not for
        earning. Until 2026-09-08 the "wealth" source returned the unmelted
        phi at the terminal too, so the own-reward arms optimised final
        WEALTH -- measured: land bought at cost was never written off (the
        3-quads-then-idle degeneracy) and stock never had to be sold."""
        if self.margin_econ_own_src == "money":
            base = self.money
        elif self.margin_econ_own_src == "revenue":
            base = self.stat_sell_rev.to(self.money.dtype) + self.starting_money
        elif self.margin_econ_own_src == "wealth":
            # UNMELTED total wealth (money + assets at value): the E1-proven
            # ignition base — production creates value, transactions are
            # neutral swaps (churn-immune by construction).
            base = self._phi_raw()
        else:
            base = phi_now
        if terminal is None:
            return base
        return torch.where(terminal.view(-1, 1), self.money.to(base.dtype), base)

    def _gap_pot(self, gap, mode=None):
        """Compressed gap potential (odd => zero-sum; potential-based =>
        telescoping). symlog: sign*log1p|x|. linlog: linear to |x|<=1 then
        sign*(1+ln|x|), C1 at the knee. sqrt: sign*sqrt|x| — milder summit
        decay (x^-1/2 vs x^-1) for wealth-maxing stages; targets ~5 at 30k."""
        mode = mode or self.margin_econ_pot
        ax = gap.abs()
        if mode == "linlog":
            mag = torch.where(ax <= 1.0, ax, 1.0 + torch.log(ax.clamp(min=1.0)))
        elif mode == "sqrt":
            mag = torch.sqrt(ax)
        elif mode == "linear":
            # gap arrives pre-divided by 1000 -> value / cap, uncompressed
            mag = ax * (1000.0 / self.margin_econ_cap)
        else:
            mag = torch.log1p(ax)
        return torch.sign(gap) * mag

    def _own_pot_fn(self, own):
        """Own-potential compression: margin_econ_own_pot if set, else the
        gap's mode (backward compatible)."""
        return self._gap_pot(own, self.margin_econ_own_pot or self.margin_econ_pot)

    def _resolve_pair_mixed(self, ot, it, q, nasty):
        """EXACT closed-form joint resolution of nasty pairs (same item,
        cross-player, at least one BUYP). Replaces the bounded lockstep.

        Rests on the lockstep's own semantics: quotes come from ROUND-START
        inventory and the players' commits touch disjoint player state, so
        each round is a pure function of the round-start table index a
        (price > 1 iff a < floor index f).

        sell+buy, per round a' = a + (P(a)>1) - 1 => three regimes:
          A: a >= f+1  both quotes at the floor (1); a drifts -1/round
          B: a == f    one round at (1, P(f-1)); a -> f-1
          C: a <  f    inventory STATIONARY (+1 sell, -1 buy):
                       constant prices, pure arithmetic
        buy+buy: shared quote P(a-1), a drifts -2/round: floor stretch at
        price 1, then stride-2 prefix sums (S2) + searchsorted money cap.

        Joint rounds run exactly while BOTH sides can transact (min of
        linear caps). Leftovers return in q_left and resolve via the fast
        path, whose own caps reproduce solo/abort semantics exactly (a
        player who failed a joint round executes 0 solo units at the same
        quote; a phase stopped early leaves the next phase's gate false).
        Prices are integers, so equality with the lockstep is bitwise.
        """
        N, d = self.N, self.device
        f64 = self.money.dtype
        zN = torch.zeros(N, dtype=torch.long, device=d)
        is_sell = ot == OT_SELL
        sb = nasty & (is_sell[:, 0] ^ is_sell[:, 1])
        bb = nasty & (ot[:, 0] == OT_BUYP) & (ot[:, 1] == OT_BUYP)
        itc = it[:, 0].clamp(0, NP - 1)                          # shared item
        f = self.floor_idx.gather(0, itc)
        q_left = q.clone()

        # ================ sell + buy ================
        s0 = is_sell[:, 0]                                       # p0 is seller?
        rsel = lambda x: torch.where(s0, x[:, 0], x[:, 1])
        rbuy = lambda x: torch.where(s0, x[:, 1], x[:, 0])
        a = self.minv.gather(1, itc.unsqueeze(1)).squeeze(1) - self.tab_lo
        q_s, q_b = rsel(q_left), rbuy(q_left)
        stk = self.shed[:, :, :NP].gather(
            2, itc.view(N, 1, 1).expand(N, P, 1)).squeeze(-1)    # [N,P]
        stock = rsel(stk)
        m_b = rbuy(self.money)
        room = (self.shed_capacity - rbuy(self.shed.sum(-1))).clamp(min=0)
        rev_s = zN.clone(); cost_b = zN.clone()
        k_units = zN.clone(); inv_d = zN.clone()

        # phase A: both quotes at the floor -> 1 coin/round, a -1/round
        w = torch.minimum(torch.minimum((a - f).clamp(min=0),
                                        torch.minimum(q_s, q_b)),
                          torch.minimum(stock,
                                        torch.minimum(m_b.to(torch.long), room)))
        w = torch.where(sb, w.clamp(min=0), zN)
        rev_s += w; cost_b += w; k_units += w; inv_d -= w
        q_s = q_s - w; q_b = q_b - w; stock = stock - w
        m_b = m_b - w.to(f64); room = room - w; a = a - w

        # phase B: a == f, one round at (1, P(f-1))
        raw1 = (a + self.tab_lo - 1).unsqueeze(1)
        pB = self._price_of(itc.unsqueeze(1), raw1).squeeze(1)
        atB = sb & (a == f) & (q_s > 0) & (q_b > 0) & (stock > 0) \
            & (m_b >= pB.to(f64)) & (room > 0)
        one = atB.long()
        rev_s += one; cost_b += one * pB; k_units += one; inv_d -= one
        q_s = q_s - one; q_b = q_b - one; stock = stock - one
        m_b = m_b - (one * pB).to(f64); room = room - one; a = a - one

        # phase C: a < f, inventory stationary, constant prices
        rawa = (a + self.tab_lo).unsqueeze(1)
        pS = self._price_of(itc.unsqueeze(1), rawa).squeeze(1)
        pC = self._price_of(itc.unsqueeze(1), rawa - 1).squeeze(1)
        km = torch.div(m_b, pC.to(f64), rounding_mode="floor") \
            .to(torch.long).clamp(min=0)
        k = torch.minimum(torch.minimum(q_s, q_b),
                          torch.minimum(stock, torch.minimum(km, room)))
        k = torch.where(sb & (a < f), k.clamp(min=0), zN)
        rev_s += k * pS; cost_b += k * pC; k_units += k
        q_s = q_s - k; q_b = q_b - k
        stock = stock - k
        m_b = m_b - (k * pC).to(f64); room = room - k

        # abort semantics: a player whose NEXT attempt fails is canceled
        # (lockstep zeroes remaining at the fail round). Without this the
        # fast-path leftover could RESURRECT — e.g. a money-dead buyer
        # becomes affordable again after the seller's solo units move the
        # price. The dead never re-quote.
        pN = self._price_of(itc.unsqueeze(1),
                            (a + self.tab_lo - 1).unsqueeze(1)).squeeze(1)
        q_s = torch.where((q_s > 0) & (stock <= 0), zN, q_s)
        q_b = torch.where((q_b > 0) & ((room <= 0) | (m_b < pN.to(f64))),
                          zN, q_b)

        # apply (masked to sb rows); seller-column mask sm
        sm = torch.stack([s0, ~s0], 1)
        msb = sb.unsqueeze(1)
        gate = lambda x: torch.where(msb, x, torch.zeros_like(x))
        self.money += gate(torch.where(sm, rev_s.unsqueeze(1),
                                       -cost_b.unsqueeze(1)).to(f64))
        self.shed[:, :, :NP].scatter_add_(
            2, itc.view(N, 1, 1).expand(N, P, 1),
            gate(torch.where(sm, -k_units.unsqueeze(1),
                             k_units.unsqueeze(1))).unsqueeze(-1))
        self.minv.scatter_add_(1, itc.unsqueeze(1),
                               torch.where(sb, inv_d, zN).unsqueeze(1))
        self.stat_sell_rev += gate(torch.where(sm, rev_s.unsqueeze(1),
                                               torch.zeros_like(sm, dtype=torch.long)))
        self.stat_sell_units += gate(torch.where(sm, k_units.unsqueeze(1),
                                                 torch.zeros_like(sm, dtype=torch.long)))
        q_left = torch.where(msb, torch.where(sm, q_s.unsqueeze(1),
                                              q_b.unsqueeze(1)), q_left)

        # ================ buy + buy ================
        a2 = self.minv.gather(1, itc.unsqueeze(1)).squeeze(1) - self.tab_lo
        room2 = (self.shed_capacity - self.shed.sum(-1)).clamp(min=0)   # [N,P]
        e0 = a2 - 1
        # floor stretch: shared quote 1 while e0 - 2j >= f
        wf_max = torch.where(e0 >= f,
                             torch.div(e0 - f, 2, rounding_mode="floor") + 1, zN)
        cap = torch.minimum(torch.minimum(q_left[:, 0], q_left[:, 1]),
                            torch.minimum(room2[:, 0], room2[:, 1]))
        cap = torch.minimum(cap, self.money.min(dim=1).values.to(torch.long))
        wf = torch.where(bb, torch.minimum(wf_max, cap).clamp(min=0), zN)
        mbb = bb.unsqueeze(1)
        gbb = lambda x: torch.where(mbb, x, torch.zeros_like(x))
        self.money -= gbb(wf.unsqueeze(1).expand(N, P).to(f64))
        self.shed[:, :, :NP].scatter_add_(
            2, itc.view(N, 1, 1).expand(N, P, 1),
            gbb(wf.unsqueeze(1).expand(N, P)).unsqueeze(-1))
        self.minv.scatter_add_(1, itc.unsqueeze(1),
                               (-2 * torch.where(bb, wf, zN)).unsqueeze(1))
        q_bb = q_left - gbb(wf.unsqueeze(1).expand(N, P))
        room2 = room2 - gbb(wf.unsqueeze(1).expand(N, P))
        a2 = a2 - 2 * torch.where(bb, wf, zN)

        # stride-2 stretch (all quotes > 1). If the floor stretch stopped
        # early, e >= f keeps the gate false -> 0 joint units, solo handles.
        e = (a2 - 1).clamp(min=0)
        par = e & 1
        m_e = e >> 1
        S2f = self.S2.reshape(NP * 2, -1)
        Gm = S2f.shape[1] - 1
        row = itc * 2 + par                                       # [N]
        # S2 is exclusive-top (S2[m] sums table indices < m): k units at
        # e, e-2, .., e-2(k-1) cost S2[m_e+1] - S2[m_e+1-k]
        mhi = (m_e + 1).clamp(max=Gm)
        s_hi = S2f[row, mhi]                                      # [N]
        target = (s_hi.unsqueeze(1) - self.money).clamp(min=0.0)  # [N,P]
        res = torch.searchsorted(
            S2f, target.reshape(1, N * P).expand(NP * 2, N * P).contiguous())
        mth = res.gather(0, row.repeat_interleave(P).view(1, N * P)) \
            .view(N, P)
        km2 = (mhi.unsqueeze(1) - mth).clamp(min=0)               # [N,P]
        k2 = torch.minimum(torch.minimum(q_bb[:, 0], q_bb[:, 1]),
                           torch.minimum(room2[:, 0], room2[:, 1]))
        k2 = torch.minimum(k2, torch.minimum(km2[:, 0], km2[:, 1]))
        k2 = torch.minimum(k2, mhi)
        k2 = torch.where(bb & (e < f) & (a2 >= 1), k2.clamp(min=0), zN)
        s_lo = S2f[row, (mhi - k2).clamp(min=0, max=Gm)]
        cost2 = (s_hi - s_lo).to(f64)                             # per player
        self.money -= gbb(cost2.unsqueeze(1).expand(N, P))
        self.shed[:, :, :NP].scatter_add_(
            2, itc.view(N, 1, 1).expand(N, P, 1),
            gbb(k2.unsqueeze(1).expand(N, P)).unsqueeze(-1))
        self.minv.scatter_add_(1, itc.unsqueeze(1),
                               (-2 * torch.where(bb, k2, zN)).unsqueeze(1))
        q_bb = q_bb - gbb(k2.unsqueeze(1).expand(N, P))
        room2 = room2 - gbb(k2.unsqueeze(1).expand(N, P))
        # same abort rule as sb: cancel players whose next attempt fails at
        # the post-joint quote (the partner's solo units must not revive them)
        invn = self.minv.gather(1, itc.unsqueeze(1))              # [N,1]
        pN2 = self._price_of(itc.unsqueeze(1).expand(N, P).contiguous(),
                             (invn - 1).expand(N, P).contiguous())
        dead = (q_bb > 0) & ((room2 <= 0) | (self.money < pN2.to(f64)))
        q_bb = torch.where(mbb & dead, torch.zeros_like(q_bb), q_bb)
        q_left = torch.where(mbb, q_bb, q_left)
        return q_left

    def _lockstep_index(self, ot, it, q, max_iter, return_remaining=False):
        """Reference unit-at-a-time path for SELL/BUY_PRODUCT interleaves,
        bounded iterations (no per-round host syncs; finished/failed envs run
        masked no-ops). Seeds/animals resolve in _resolve_fixed_price."""
        N, d = self.N, self.device
        remaining = torch.where(
            (ot == OT_SELL) | (ot == OT_BUYP), q, torch.zeros_like(q))
        for _ in range(min(max_iter, 1100)):
            act = remaining > 0
            price_now = self.prices()                        # [N,NP]
            committed = torch.zeros(N, P, dtype=torch.bool, device=d)
            # quotes: shared pre-commit inventory for both players
            sell_q = price_now.gather(1, it.clamp(0, NP - 1) * 0 + it.clamp(0, NP - 1))
            # (per-player item gather)
            item_c = it.clamp(0, NP - 1)
            quote_sell = price_now.unsqueeze(1).expand(N, P, NP).gather(
                2, item_c.unsqueeze(-1)).squeeze(-1)
            buy_inv = self.minv.unsqueeze(1).expand(N, P, NP).gather(
                2, item_c.unsqueeze(-1)).squeeze(-1) - 1
            quote_buyp = self._price_of(item_c, buy_inv)
            for p in range(P):                               # commit p0 then p1
                ap = act[:, p]
                otp, itp = ot[:, p], it[:, p]
                # SELL
                m = ap & (otp == OT_SELL)
                if True:   # masked ops run unconditionally (a .any() would host-sync)
                    have = self.shed[:, p, :NP].gather(1, itp.clamp(0, NP - 1)
                                                       .unsqueeze(-1)).squeeze(-1) > 0
                    okm = m & have
                    pr = quote_sell[:, p]
                    self.money[:, p] += torch.where(okm, pr.to(self.money.dtype),
                                                    torch.zeros_like(self.money[:, p]))
                    self.stat_sell_rev[:, p] += torch.where(okm, pr,
                                                            torch.zeros_like(pr))
                    self.stat_sell_units[:, p] += okm.long()
                    one = okm.long()
                    self.shed[:, p, :NP].scatter_add_(
                        1, itp.clamp(0, NP - 1).unsqueeze(-1), -one.unsqueeze(-1))
                    add_inv = (okm & (pr > 1)).long()
                    self.minv.scatter_add_(1, itp.clamp(0, NP - 1).unsqueeze(-1),
                                           add_inv.unsqueeze(-1))
                    committed[:, p] |= okm
                    remaining[:, p] -= okm.long()
                    fail = m & ~have
                    remaining[:, p] = torch.where(fail, torch.zeros_like(remaining[:, p]),
                                                  remaining[:, p])
                # BUY_PRODUCT
                m = ap & (otp == OT_BUYP)
                if True:   # masked ops run unconditionally (a .any() would host-sync)
                    pr = quote_buyp[:, p]
                    room_ok = self.shed[:, p].sum(-1) < self.shed_capacity
                    okm = m & (self.money[:, p] >= pr.to(self.money.dtype)) & room_ok
                    self.money[:, p] -= torch.where(okm, pr.to(self.money.dtype),
                                                    torch.zeros_like(self.money[:, p]))
                    one = okm.long()
                    self.shed[:, p, :NP].scatter_add_(
                        1, itp.clamp(0, NP - 1).unsqueeze(-1), one.unsqueeze(-1))
                    self.minv.scatter_add_(1, itp.clamp(0, NP - 1).unsqueeze(-1),
                                           -one.unsqueeze(-1))
                    committed[:, p] |= okm
                    remaining[:, p] -= one
                    fail = m & ~okm
                    remaining[:, p] = torch.where(fail, torch.zeros_like(remaining[:, p]),
                                                  remaining[:, p])
        if return_remaining:
            return remaining

    def check_price_table_range(self):
        """Market inventory must stay inside the precomputed price grid.

        Indices are clamped in the hot path (no per-step host sync), so an
        escape would silently return boundary prices instead of failing.
        Call from tests / long-run diagnostics.
        """
        lo = int(self.minv.min())
        hi = int(self.minv.max())
        assert self.tab_lo <= lo and hi <= self._tab_hi, (
            f"market inventory [{lo}, {hi}] escaped the price table window "
            f"[{self.tab_lo}, {self._tab_hi}] — prices would be silently clamped")
        return lo, hi

    def _resolve_index_fast(self, ot, it, q):
        """Closed-form resolution of one order index via prefix-sum tables.

        Handles: BUY_SEED/BUY_ANIMAL (fixed prices), solo SELLs, SELL+SELL
        same-item pairs (engine quotes both players the same pre-commit price,
        inventory advances 2/round), and solo BUY_PRODUCTs (searchsorted
        money-abort). Same-item pairs involving a buy are routed to the loop
        by the caller. Exactness is enforced by the parity harness.
        """
        N, d = self.N, self.device
        money = self.money
        f64 = money.dtype
        active = ((ot == OT_SELL) | (ot == OT_BUYP)
                  | (ot == OT_SEED) | (ot == OT_ANIM)) & (q > 0)

        # ---- BUY_SEED: k = min(q, money // cost) --------------------------
        m = active & (ot == OT_SEED)
        it_c = it.clamp(0, NC - 1)
        cost = self.c_seed.gather(0, it_c.view(-1)).view(N, P).to(f64)
        k = torch.minimum(q, (money / cost).floor().long().clamp(min=0))
        k = torch.where(m, k, torch.zeros_like(k))
        money -= k.to(f64) * cost
        self.seeds.scatter_add_(2, it_c.unsqueeze(-1), k.unsqueeze(-1))

        # ---- BUY_ANIMAL: also bounded by shed room ------------------------
        m = active & (ot == OT_ANIM)
        it_a = it.clamp(0, NA - 1)
        cost = self.a_cost.gather(0, it_a.view(-1)).view(N, P).to(f64)
        room = (self.shed_capacity - self.shed.sum(-1)).clamp(min=0)
        k = torch.minimum(torch.minimum(q, room),
                          (money / cost).floor().long().clamp(min=0))
        k = torch.where(m, k, torch.zeros_like(k))
        money -= k.to(f64) * cost
        self.shed[:, :, NP:].scatter_add_(2, it_a.unsqueeze(-1), k.unsqueeze(-1))

        # ---- SELLs --------------------------------------------------------
        ms = active & (ot == OT_SELL)
        it_p = it.clamp(0, NP - 1)
        stock = self.shed[:, :, :NP].gather(2, it_p.unsqueeze(-1)).squeeze(-1)
        k_tot = torch.where(ms, torch.minimum(q, stock), torch.zeros_like(q))
        a0 = (self.minv.gather(1, it_p) - self.tab_lo).clamp(min=0)
        f = self.floor_idx.gather(0, it_p.view(-1)).view(N, P)

        pair = ms[:, 0] & ms[:, 1] & (it_p[:, 0] == it_p[:, 1]) \
            & (k_tot[:, 0] > 0) & (k_tot[:, 1] > 0)              # [N]
        r = torch.where(pair, torch.minimum(k_tot[:, 0], k_tot[:, 1]),
                        torch.zeros_like(k_tot[:, 0]))
        ap0 = a0[:, 0]                                            # shared item => same a
        rf = torch.where(pair, ((f[:, 0] - ap0 + 1) // 2).clamp(min=0)
                         .minimum(r), torch.zeros_like(r))
        par = ap0 & 1
        m0 = ap0 >> 1
        item0 = it_p[:, 0]
        s_lo = self.S2[item0, par, m0]
        s_hi = self.S2[item0, par, (m0 + rf).clamp(max=self.S2.shape[2] - 1)]
        rev_shared = torch.where(pair, s_hi - s_lo + (r - rf).to(f64),
                                 torch.zeros(N, dtype=f64, device=d))
        # shared phase: both players receive rev_shared; inventory +2*rf
        money += rev_shared.unsqueeze(1) * ms.to(f64)             # only sellers (pair => both)
        self.minv.scatter_add_(1, item0.unsqueeze(-1),
                               (2 * rf * pair.long()).unsqueeze(-1))
        # solo phase (non-pair sellers, plus each pair seller's remainder)
        a_eff = torch.where(pair.unsqueeze(1), (a0 + 2 * rf.unsqueeze(1)), a0)
        k_eff = torch.where(pair.unsqueeze(1), k_tot - r.unsqueeze(1), k_tot)
        k1 = (f - a_eff).clamp(min=0).minimum(k_eff)
        Gt1 = self.S1.shape[1] - 1
        s_lo = self.S1[it_p.view(-1), a_eff.view(-1).clamp(max=Gt1)].view(N, P)
        s_hi = self.S1[it_p.view(-1),
                       (a_eff + k1).view(-1).clamp(max=Gt1)].view(N, P)
        rev_solo = torch.where(ms & (k_eff > 0),
                               s_hi - s_lo + (k_eff - k1).to(f64),
                               torch.zeros_like(s_lo))
        money += rev_solo
        inv_add = torch.where(ms, k1, torch.zeros_like(k1))
        for p in range(P):
            self.minv.scatter_add_(1, it_p[:, p].unsqueeze(-1),
                                   inv_add[:, p].unsqueeze(-1))
        self.shed[:, :, :NP].scatter_add_(2, it_p.unsqueeze(-1), -k_tot.unsqueeze(-1))
        self.stat_sell_rev += torch.where(ms, rev_shared.unsqueeze(1) + rev_solo,
                                          torch.zeros_like(rev_solo)).long()
        self.stat_sell_units += k_tot

        # ---- solo BUY_PRODUCTs (same-item buy pairs never reach here) -----
        mb = active & (ot == OT_BUYP)
        room = (self.shed_capacity - self.shed.sum(-1)).clamp(min=0)
        ab = (self.minv.gather(1, it_p) - self.tab_lo).clamp(min=1)
        s_a = self.S1[it_p.view(-1), ab.view(-1).clamp(max=Gt1)].view(N, P)
        # smallest m with S1[item, m] >= S1[item, a] - money -> k_money = a - m
        target = (s_a - money).clamp(min=0.0)
        res = torch.searchsorted(
            self.S1, target.view(1, -1).expand(NP, -1).contiguous())    # [9, N*P]
        mth = res.gather(0, it_p.view(1, -1)).view(N, P)
        k = torch.minimum(torch.minimum(q, room), (ab - mth).clamp(min=0))
        k = torch.where(mb, k, torch.zeros_like(k))
        cost = s_a - self.S1[it_p.view(-1),
                             (ab - k).view(-1).clamp(min=0, max=Gt1)].view(N, P)
        money -= torch.where(mb, cost, torch.zeros_like(cost))
        self.shed[:, :, :NP].scatter_add_(2, it_p.unsqueeze(-1), k.unsqueeze(-1))
        for p in range(P):
            self.minv.scatter_add_(1, it_p[:, p].unsqueeze(-1),
                                   -k[:, p].unsqueeze(-1))

    def _phi(self, melt=True):
        """Shaping potential [N,P]: money + marked-to-market asset value.

        seeds at seed cost; shed products at current price; shed/placed
        animals at purchase cost; growing plants at seed cost + accrued yield
        x product price; animal tile yield x product price. Any phi is
        unbiased (telescoping) as long as the terminal step uses money only.
        """
        price = self.prices().to(torch.float64)                      # [N,NP]
        phi = self.money.clone()
        assets = torch.zeros_like(phi)
        phi = assets                                                  # accumulate assets
        # CAPITAL accumulator: the cost-basis terms (seeds, animals, standing
        # plants, land). Everything else added to phi is sellable INVENTORY.
        cap_acc = torch.zeros_like(phi)
        seed_val = (self.seeds.to(torch.float64)
                    * self.c_seed.to(torch.float64)).sum(-1)
        # A crop is worth what it will produce, not what the seed cost. Priced
        # at cost, BUY_SEED was phi-neutral, so a strawberry seed bought on the
        # last day -- which can never be usefully planted -- read as free. The
        # error was exactly the seed price at every day of the season.
        if not self.phi_crop_produce_only:
            phi += seed_val
            cap_acc += seed_val
        # Items a unit is CARRYING are wealth exactly as much as items sitting
        # in the shed. Leaving uinv out made PICKUP an instant loss of the
        # item's full value (measured: pick up a cow, phi falls 397 and stays
        # down for every turn of the walk) refunded only on a successful
        # PLACE, so any exploratory pickup that did not complete was a
        # permanent penalty. HARVEST routes produce through uinv too, so every
        # harvest was a loss until the unit walked back and deposited. That is
        # the gradient telling the policy never to pick anything up, and it is
        # where the animal chain died: audits found animals bought into the
        # shed and structures built, but ZERO ever transported to one.
        # Counting uinv makes PICKUP / carry / PLACE exactly neutral and pays
        # harvest at the moment of harvest.
        carried = self.uinv.sum(2).to(torch.float64)                 # [N,P,NI]
        stock_anim = ((self.shed[:, :, NP:].to(torch.float64)
                       + carried[:, :, NP:])
                      * self.a_cost.to(torch.float64)).sum(-1)
        if not self.phi_animal_produce_only:
            phi += stock_anim
            cap_acc += stock_anim
        is_plant = self.kind == K_PLANT
        crop = self.crop.clamp(0, NC - 1)
        seedc = self.c_seed.gather(0, crop.reshape(-1)).reshape_as(crop).to(torch.float64)
        is_anim = self.animal > 0
        ai = (self.animal - 1).clamp(0, NA - 1)
        acost = self.a_cost.gather(0, ai.reshape(-1)).reshape_as(ai).to(torch.float64)
        aprod = self.a_prod.gather(0, ai.reshape(-1)).reshape_as(ai)
        # purchase/production COST of standing plants and animals is the same
        # either way; only the yield-and-stock valuation differs.
        plant_cost = torch.where(is_plant, seedc, torch.zeros_like(seedc)).sum(-1)
        anim_cost = torch.where(is_anim, acost, torch.zeros_like(acost)).sum(-1)
        # An animal is worth what it will produce, not what it cost. Priced
        # at cost, a cow bought on the final turn read as -298 instead of the
        # -400 it plainly is, and a mid-season one was out by 400 in the other
        # direction. Dropping the basis makes BUY a flat -400 on every day and
        # the total exactly (output - price) at every point in the season.
        keep_plant = 0.0 if self.phi_crop_produce_only else plant_cost
        keep_anim = 0.0 if self.phi_animal_produce_only else anim_cost
        if not (self.phi_crop_produce_only and self.phi_animal_produce_only):
            phi = phi + keep_plant + keep_anim
            cap_acc = cap_acc + keep_plant + keep_anim
        # ---- WHAT THE ANIMAL IS ABOUT TO DELIVER ----
        # An animal is worth what you paid for it the day you place it, and
        # its worth climbs as its next delivery approaches; when the delivery
        # lands, the milk moves into the shed (counted above) and the animal
        # drops back to its base worth and starts climbing again. Nothing
        # jumps at the delivery.
        #
        # Caring makes the climb STEEPER rather than adding a separate
        # payment: CARE+FEED banks one more unit of produce into the game's
        # pending_care_bonus, the next delivery is bigger by that much, so the
        # thing we are pro-rating grows. That is real engine state, not
        # shaping -- it is why a cared-for cow delivers ~39 milk a game
        # instead of 12, and why the reference agents farm animals at all
        # (Bea: 8 cows + 5 sheep, 733 milk sold, only 7 crop tiles).
        #
        # Size of the next delivery, exactly as the engine computes it:
        #     min(cap, held + 1 + banked) - held
        # The game discards anything past the per-animal cap, so caring beyond
        # it is worth nothing and must pay nothing.
        #
        # Approximation, self-correcting within a day: today's CARE is counted
        # as banked, but on a delivery day the engine applies only what was
        # banked BEFORE today (today's care rolls to the following delivery).
        a_px = price.unsqueeze(1).expand(-1, P, -1).gather(2, aprod)
        a_px = a_px.to(torch.float64)
        yf = self.yieldu.to(torch.float64)
        amax = (self.a_maxheld.gather(0, ai.reshape(-1)).reshape_as(ai)
                .to(torch.float64))
        afirst = (self.a_first.gather(0, ai.reshape(-1)).reshape_as(ai)
                  .clamp(min=1).to(torch.float64))
        aint = (self.a_int.gather(0, ai.reshape(-1)).reshape_as(ai)
                .clamp(min=1).to(torch.float64))
        # REFLECT THE LIVE STATE, do not anticipate. `self.bonus` is real
        # banked produce sitting in engine state; it is cashed if the animal
        # is fed on the delivery night and wiped by `bonus.masked_fill_(prod,
        # 0)` (:2347) either way. So count it while it exists and let the drop
        # land when the engine actually destroys it -- a delivery reached
        # unfed. Gating it on `tended` invented a failure that had not
        # happened yet (the animal may still be fed later today) and made phi
        # swing by the whole bank every midnight on a farm where nothing went
        # wrong. Today's not-yet-banked care+feed is likewise left out: it
        # enters at midnight, when the engine actually banks it.
        banked = self.bonus.to(torch.float64)
        pending = (torch.minimum(amax, yf + 1.0 + banked) - yf).clamp(min=0.0)
        # how far along we are toward that delivery. Before the first one the
        # window is first_yield_day; after, it is the interval. days_until is
        # 0 on a delivery day (it lands tonight) -> fully climbed.
        # ENGINE PHASE (fixed 2026-09-08): the nightly refresh at the end of
        # day d uses next_day = d + 1, so a delivery lands at the end of day d
        # iff (d + 1 - day0 - first) >= 0 and divisible by the interval
        # (_end_of_day: dsf = nd3 - day0 - afirst; official kaggriculture
        # _daily_refresh_animals). A cow placed on day 0 delivers at the
        # midnight ENDING day 7, not day 8. The old form (without the +1)
        # was a day late: phi dropped by a whole delivery on every non-
        # delivery midnight and jumped on the real one (measured -242 per
        # cow, -350 per sheep, -99 per strawberry night), and n_ev/fits
        # judged every delivery a day later than it lands, so the last one
        # that could still be sold on day 29 read as unsellable.
        dsf = (self._day_t.view(-1, 1, 1) - self.day0).to(torch.float64) \
            - afirst + 1.0
        k = torch.remainder(dsf, aint)
        days_until = torch.where(dsf < 0, -dsf, torch.remainder(aint - k, aint))
        # PER TURN, not per day. Deliveries land at the END of a day, so from
        # turn h the distance is (days_until + 1 - h/24) days. The day-only
        # form was flat for all 24 turns and could not reach 0: a cow sat at
        # HALF the morning after a delivery, and a goose (interval 1) was
        # pinned at full for its whole life, so an approaching payout paid
        # nothing on any turn. The first cycle spans afirst day-ends from the
        # placement day (ends of days day0 .. day0+first-1), which is why its
        # denominator differs from the interval.
        hod1 = torch.remainder(self._step_t.to(torch.float64), 24.0) / 24.0
        hod = hod1.view(-1, 1, 1)
        eff = days_until + 1.0 - hod
        # The first cycle runs afirst days and ends when the first delivery
        # LANDS (end of the dsf == 0 day). Switching to the interval on that
        # day instead dropped the ramp the night before the first delivery
        # with nothing happening (cow 7/8 -> 1/2, goose 3/4 -> 0).
        first_cyc = (dsf <= 0) if self.phi_first_cycle_fix else (dsf < 0)
        denom = torch.where(first_cyc, afirst, aint)
        prog = (1.0 - eff / denom).clamp(0.0, 1.0)
        # `pending` is priced with every other good, in the pool below -- NOT
        # at the quote. Pricing it at units x quote made phi claim ten cows'
        # milk was worth ten times one cow's (measured: 1,360 per cow at 1, 5
        # and 10 cows), and made a DELIVERY a small loss: the sixth milk was
        # worth 160 while pending and ~150 the moment it landed, so phi fell
        # by 10 exactly when the animal produced. Same mark-to-market error
        # already fixed for shed stock.
        # HORIZON GATE. Progress only counts toward a delivery that can still
        # land AND be sold before the bell -- the same `hzn >= 0` test the
        # forward stream applies. Without it the ramp paid for a payout that
        # can never arrive: a cow placed on the final turn was still worth
        # 15.33, and one placed on day 25 accrued ramp every turn toward a
        # delivery due on day 33.
        total_days = self.episode_steps // 24
        d_left = (total_days - 1 - self._day_t).clamp(min=0)          # [N]
        fits = (d_left.view(-1, 1, 1).to(torch.float64) - 1.0
                - days_until) >= 0
        pend = torch.where(is_anim & fits, prog * pending,
                           torch.zeros_like(pending))
        # ---- STREAM PREMIUM (2026-08-25) ----
        # Everything above values an animal at cost + ONE pro-rated delivery;
        # the rest of its lifetime stream (3-11x cost) was invisible at the
        # moment of decision. Measured consequence (husbandry probe): the
        # buy is a zero followed by a fed-charged valley, so no lineage ever
        # learned bare acquisition, and gates died. This term credits the
        # remaining BASE deliveries beyond the pending one, in advance, at
        # phi_stream_beta confidence (earn-the-rest-by-doing-it):
        #   units = beta * (n_remaining_events - prog), fed animals only.
        # Declines 1/interval per day (a day-20 cow IS worth less than a
        # day-5 cow); one unfed strike zeroes it (one more kills the
        # animal); re-placing resets day0 so un-place/re-place strictly
        # loses. Priced on the liquidation curve with everything else, so
        # ten cows' future milk is NOT ten times one cow's.
        # `total_days` / `d_left` are computed above, with the horizon gate on
        # the delivery ramp. Counts stay day-granular on purpose: a delivery
        # either fits before the bell or it does not, and that is decided at a
        # day boundary. Making this fractional made the count of remaining
        # deliveries fall at 6am instead of midnight, a mid-morning cliff in
        # phi. The per-turn signal comes from the ramps, which hand off to
        # these counts rather than duplicating them.
        stream = None
        if self.phi_stream_beta > 0:
            hzn = (d_left.view(-1, 1, 1).to(torch.float64) - 1.0
                   - days_until)                                     # [N,P,G]
            n_ev = torch.where(hzn >= 0, hzn.div(aint).floor() + 1.0,
                               torch.zeros_like(hzn))
            fed_ok = is_anim & (self.consec < 1)
            if self.phi_stream_max:
                # MAX EFFICIENCY. Every remaining delivery that fits, each at
                # what a fully cared and fed animal delivers:
                #   later ones:  min(cap, 1 + interval)   (interval nights
                #                bank into each, the delivery night's care
                #                included, :2559-2563)
                #   the next:    min(cap, 1 + banked + days_until), the best
                #                it can still reach: tonight and every night
                #                before the delivery night can still bank.
                # A missed care or feed night never banks, so the next one
                # loses exactly the unit that is gone for good (nothing while
                # the cap has slack, as in a first cycle). A delivery drops
                # the count by one. Tile stock is ignored here: collecting is
                # assumed; the ramp (`pend`) prices the live delivery.
                full = torch.minimum(amax, 1.0 + aint)
                nxt = torch.minimum(amax, 1.0 + banked + days_until)
                stream = self.phi_stream_beta * torch.where(
                    is_anim & (n_ev >= 1.0),
                    nxt + (n_ev - 1.0).clamp(min=0.0) * full,
                    torch.zeros_like(n_ev))
            elif not self.phi_stream_tiers:
                stream = self.phi_stream_beta * torch.where(
                    fed_ok, (n_ev - prog).clamp(min=0.0),
                    torch.zeros_like(n_ev))
            else:
                # SAME SHAPE AS CROPS. The count steps down only when a
                # delivery actually fires; the ramp (`pend`, above) climbs
                # toward the next one additively on top of it. Subtracting
                # progress from the count instead made the pair cancel, so a
                # healthy animal showed no per-turn motion at all. Not gated
                # on feeding: a living animal always has consec <= 1 (deleted
                # at 2, :2258) and `prod` fires on schedule regardless.
                base = torch.where(is_anim, n_ev, torch.zeros_like(n_ev))
                # THE NEXT DELIVERY'S IMPROVEMENT ONLY -- the animals'
                # version of the fertiliser rule. CARE and FEED on the same
                # night bank one unit (:2275), cashed at the next delivery and
                # capped by maxheld (:2271), so `pending` is already 1 + the
                # bank. Credit the excess over a plain delivery for the NEXT
                # one, which is nearly certain, and not for later ones, which
                # need the animal kept cared and fed all the way there.
                # Gated on LIVE state only: `consec` persists through the day,
                # so an on-track animal holds this all day and feeding pays
                # nothing -- there is simply no drop. Miss a feed and consec
                # goes to 1 at the night boundary, and that is the signal.
                next_imp = torch.where(
                    fed_ok & fits & (n_ev >= 1.0),
                    (pending - 1.0).clamp(min=0.0),
                    torch.zeros_like(pending))
                stream = self.phi_stream_beta * (base + next_imp)
        manure = None
        if self.phi_manure_beta > 0:
            # Three terms mirroring milk: the unit standing on the tile now,
            # progress toward tonight's refresh once it has been collected,
            # and one per remaining night. Ungated on feeding because
            # `fert_avail |= anim` is unconditional -- feeding gates survival,
            # not manure.
            nights = d_left.view(-1, 1, 1).to(torch.float64)
            # PER-TURN RAMP toward tonight's drop, then one unit per night
            # after it. A drop on the final night cannot be sold, so the ramp
            # stops once under a day remains; and a load already standing is
            # only worth something while there is still time to collect and
            # sell it, so it closes out over the final day rather than
            # surviving to the bell as unsellable stock.
            #
            # Known cost of the ramp, accepted deliberately: tonight's drop is
            # credited as the day elapses rather than up front, so a cow
            # placed at the START of day 28 reads as worth nothing even though
            # it will certainly drop that night and sell on 29. It reaches the
            # right value by the end of that day. A discrete nightly event
            # cannot both ramp within the day and be fully counted in the
            # morning -- the alternative (count every remaining night flat) is
            # continuous but has no per-turn signal.
            have = (self.fert_avail & is_anim).to(torch.float64)
            sellable = ((self.episode_steps - 1 - self._step_t).clamp(min=0)
                        .to(torch.float64) / 24.0).clamp(max=1.0).view(-1, 1, 1)
            now = (have + (1.0 - have) * hod
                   * (nights >= 1.0).to(torch.float64)) * sellable
            # Count + additive ramp, the same shape as crops and milk: every
            # remaining night is a certain drop, and `hod` climbs toward
            # tonight's on top of that. Overcounts tonight's by the ramp,
            # deliberately, exactly as the crop stream does.
            manure = self.phi_manure_beta * torch.where(
                is_anim, now + nights, torch.zeros_like(nights))
        # ---- CROPS: ripeness, remaining harvests, and the doubling ----
        tile_frac = None
        crop_fwd = None
        if self.phi_crop_streams:
            cf = (self.c_first.gather(0, crop.reshape(-1)).reshape_as(crop)
                  .to(torch.float64).clamp(min=1.0))
            ci = (self.c_int.gather(0, crop.reshape(-1)).reshape_as(crop)
                  .to(torch.float64).clamp(min=1.0))
            cm = (self.c_maxy.gather(0, crop.reshape(-1)).reshape_as(crop)
                  .to(torch.float64))
            c_ong = self.c_ongoing.gather(0, crop.reshape(-1)).reshape_as(crop)
            age = (self._day_t.view(-1, 1, 1) - self.day0).to(torch.float64)
            # RIPENESS RAMP, per turn. A one-shot crop is handed yieldu=1 the
            # moment it is planted (:1177) but cannot be harvested until
            # age >= first, so that unit is a forward claim earned across the
            # growing period, not stock. `mat` credits it as the plant comes
            # on, moving every turn via `hod`. Ongoing crops accrue yieldu only
            # AFTER their first yield day, where this factor is already 1, so
            # the rule is uniform and only the one-shot crops ramp.
            # Gated on there being time to SELL the result -- see `ripens`.
            mat = ((age + hod) / cf).clamp(0.0, 1.0)
            # One-shot crops carry their unit from planting and HARVEST is
            # legal from age >= first at ANY hour of that day (engine:
            # `day - planted_day >= first_yield_day`), so a wheat sown on
            # day 27 is harvestable and sellable on day 29. The gate is
            # therefore `last day - day0 >= first`. (The earlier `- 2` modelled
            # a midnight landing that one-shot crops do not have and wrote
            # off every planting whose harvest fell on day 29 -- a melon sown
            # on day 19 with six units standing on day 29 was worth 0.)
            ripens = ((total_days - 1 - self.day0).to(torch.float64)
                      >= cf).to(torch.float64)
            tile_frac = torch.where(is_plant, mat * ripens,
                                    torch.ones_like(ripens))
            # REMAINING HARVESTS (repeat-yielding crops only -- wheat, carrot
            # and melon fire once and that unit is already in yieldu).
            cdsf = age - cf
            # ENGINE PHASE (fixed 2026-09-08, same rule as the animals): a
            # scheduled production lands at the end of day d iff
            # (d + 1 - day0 - first) is a non-negative multiple of the
            # interval, so the distance to the next one is measured from
            # cdsf + 1. `fired` below stays on cdsf: by the MORNING of day d
            # exactly floor((d - day0 - first)/interval) + 1 events have
            # landed, which is the count the engine's yieldu already holds.
            cdsf_n = cdsf + 1.0
            ck = torch.remainder(cdsf_n, ci)
            c_until = torch.where(cdsf_n < 0, -cdsf_n,
                                  torch.remainder(ci - ck, ci))
            # first cycle through the day the first production lands (see the
            # animals' `first_cyc`): tomato fell 7/8 -> 0 the night before
            c_first_cyc = (cdsf_n <= 0) if self.phi_first_cycle_fix else (cdsf_n < 0)
            c_prog = (1.0 - (c_until + 1.0 - hod)
                      / torch.where(c_first_cyc, cf, ci)).clamp(0.0, 1.0)
            # Harvests that have ALREADY LANDED. cdsf ticks past a multiple of
            # the interval at the same midnight the engine adds the produce to
            # yieldu, so counting the event as fired right then keeps the two
            # in lockstep: the unit leaves the forward count as it enters
            # standing stock, net ~ the earned unit, same step. The previous
            # form lagged this by a day (landed = cdsf - 1), which
            # DOUBLE-COUNTED every delivery for its first 24h (units in
            # standing AND still in forward), retracted the phantom the next
            # midnight with no action to blame, and priced one whole event
            # PAST a plant's final harvest -- +-400/tile sawteeth, ~656 of
            # phantom value on a fertilized strawberry at max yield (measured,
            # 08-31). The intra-day approach to a delivery is covered by
            # c_prog, which exists for exactly that.
            fired = torch.where(cdsf < 0, torch.zeros_like(cdsf),
                                cdsf.div(ci).floor() + 1.0)
            rem_life = (cm - fired).clamp(min=0.0)
            c_hzn = d_left.view(-1, 1, 1).to(torch.float64) - 1.0 - c_until
            rem_seas = torch.where(c_hzn >= 0, c_hzn.div(ci).floor() + 1.0,
                                   torch.zeros_like(c_hzn))
            n_h = torch.minimum(rem_life, rem_seas)
            alive_c = is_plant & c_ong
            # The forward count steps down only when a harvest actually fires
            # (`fired` increments), and a per-turn ramp climbs toward the next
            # one on top of it. Subtracting progress from the count instead --
            # the animals' arrangement -- gave a repeat crop no ramp at all
            # but a steady DOWNWARD drift of ~51 a day, a standing penalty for
            # letting a strawberry grow. This form overcounts by up to one
            # unit inside the window between deliveries, which is accepted
            # deliberately: it buys a clean per-turn climb and a count that
            # only moves on real events.
            # FERTILISER. One application costs a unit of fertiliser and sets
            # a THREE-DAY window (`fert_until = day + 2`, :1175); inside it a
            # production event yields 2 instead of 1, but only if the tile is
            # also watered that day (`add = where(watered & fert, 2, 1)`).
            # Credit only the NEXT delivery's improvement -- that one is nearly
            # certain, while later ones need the window renewed and the tile
            # kept watered. Doubling the whole forward stream instead paid
            # +456 for fertilising a strawberry whose window covers a single
            # harvest worth ~105.
            next_day = self._day_t.view(-1, 1, 1).to(torch.float64) + c_until
            # ... and only if there IS a next delivery: a crop whose harvests
            # are all spent has nothing left to double, so fertilising it must
            # pay nothing.
            next_dbl = (alive_c & (self.consec < 1) & (n_h >= 1.0)
                        & (self.fert_until.to(torch.float64) >= next_day)
                        ).to(torch.float64)
            # the ramp climbs toward a delivery that is now worth two, so it
            # is correspondingly steeper
            # The ramp only means something if a harvest is still coming: with
            # none left it was crediting progress toward a delivery that can
            # never arrive, leaving 0.48 units on every spent tile at the bell.
            has_next = (n_h >= 1.0).to(torch.float64)
            base_h = torch.where(alive_c,
                                 n_h + next_dbl
                                 + has_next * c_prog * (1.0 + next_dbl),
                                 torch.zeros_like(n_h))
            # THE DOUBLING is the crop's care-plus-feed: a harvest yields two
            # instead of one only when the tile is watered AND fertilised on
            # that day (`add = where(fert, 2, 1)`, :2334), so the forward
            # expectation needs both, exactly as the tending bonus does.
            # Live state only, same rule as the animals: `consec < 1` (watered
            # last night -- two dry days running and the plant is weeded,
            # :2320) and an ACTIVE fertiliser window. `tended` is a within-day
            # flag that clears every midnight, so including it made a healthy
            # tile's value collapse and recover daily for no reason.
            if self.phi_crop_recur_max:
                # RECURRING CROPS AT MAX EFFICIENCY (tomato, strawberry), the
                # animal design. Watering is assumed (a production lands 1
                # watered or not; 2 when watered AND fertiliser covers that
                # day, :2604-2605); fertiliser, a paid input, counts in full
                # once applied:
                #   stream = every remaining production that fits, 1 each,
                #            plus 1 for each one inside the applied fertiliser
                #            window (not just the next); held stock ignored
                #   ramp   = progress x the next production's size capped by
                #            what the plant already holds, min(cap, held +
                #            size) - held, as the animals' `pending`
                # A dry fertilised production day lands 1 instead of 2 and
                # costs that unit at its midnight; two dry days lose all.
                ci_l = ci.long()
                nd_l = next_day.long()
                fu = self.fert_until.long()
                n_dbl = torch.where(
                    fu >= nd_l,
                    torch.minimum(n_h, (fu - nd_l).div(ci_l, rounding_mode="floor")
                                  .to(torch.float64) + 1.0),
                    torch.zeros_like(n_h))
                size_next = 1.0 + (fu >= nd_l).to(torch.float64)
                held = self.yieldu.to(torch.float64)
                pending_c = (torch.minimum(cm, held + size_next) - held).clamp(min=0.0)
                base_h = torch.where(alive_c,
                                     n_h + n_dbl + has_next * c_prog * pending_c,
                                     torch.zeros_like(n_h))
            crop_fwd = self.phi_stream_beta * base_h
            if self.phi_crop_oneshot_max:
                # ONE-SHOT CROPS AT MAX EFFICIENCY (wheat, carrot, melon).
                # Their units come from WATER actions, not from the night:
                # each watering on a window day (ages window..max_yield_day)
                # adds 1 at once, 2 inside an applied fertiliser window, up
                # to max_yield (:1204-1216); HARVEST takes everything and
                # removes the plant. There is no delivery clock to ramp
                # toward, so:
                #   standing = the units on the plant, in full (no ripeness
                #              scaling; `ripens` still zeroes a crop that
                #              cannot reach first yield before the bell)
                #   stream   = min(max_yield - units, window days still to
                #              water), a day counting 2 once fertiliser
                #              covering it is applied; today counts until
                #              the plant is watered.
                # Watering moves a unit from stream to standing: neutral. A
                # dry window day drops out of the stream at midnight, costing
                # a unit only when the cap has no slack left. An early
                # harvest drops exactly the increments given up.
                one = is_plant & ~c_ong
                ws1 = self.c_window.gather(0, crop.reshape(-1)).reshape_as(crop)
                myd1 = self.c_myd.gather(0, crop.reshape(-1)).reshape_as(crop)
                today = self._day_t.view(-1, 1, 1).long()
                lo = torch.maximum(today + self.tended.long(), self.day0 + ws1)
                hi = torch.minimum(self.day0 + myd1,
                                   torch.full_like(today, total_days - 1))
                n_days = (hi - lo + 1).clamp(min=0)
                n_fert = (torch.minimum(hi, self.fert_until) - lo + 1).clamp(min=0)
                room = (cm - self.yieldu.to(torch.float64)).clamp(min=0.0)
                add1 = torch.minimum(room, (n_days + n_fert).to(torch.float64))
                tile_frac = torch.where(one, ripens, tile_frac)
                crop_fwd = crop_fwd + torch.where(
                    one, self.phi_stream_beta * add1 * ripens,
                    torch.zeros_like(add1))
        if self.phi_goods_only:
            # GOODS THAT EXIST, NOTHING FORECAST. Value = money + what the
            # farm physically holds, at what it would fetch now: shed and
            # carried stock, product standing on an animal tile, the units on
            # a plant, and the manure unit an animal has dropped. No ramp
            # toward a delivery, no stream of future ones, no manure nights,
            # no ripeness scaling. Crops and animals follow one rule: a unit
            # counts from the moment the engine creates it (an animal delivery
            # or a recurring crop's production at midnight, a one-shot's unit
            # at planting and at each window WATER, manure at midnight) and
            # then moves at par through harvest, collect, carry, drop and
            # sale. A one-shot that cannot reach its first yield day before
            # the bell holds units that can never be harvested: worth nothing.
            pend = torch.zeros_like(pend)
            stream = None
            crop_fwd = None
            manure = (self.fert_avail & is_anim).to(torch.float64)
            cf0 = self.c_first.gather(0, crop.reshape(-1)).reshape_as(crop)
            can_ripen = ((total_days - 1 - self.day0) >= cf0).to(torch.float64)
            one_shot = is_plant & ~self.c_ongoing.gather(
                0, crop.reshape(-1)).reshape_as(crop)
            tile_frac = torch.where(one_shot, can_ripen,
                                    torch.ones_like(can_ripen))
        if self.phi_liquid:
            # LIQUIDATION value: what the stock would actually fetch, not
            # units x top-of-book quote. Selling walks the price down the
            # inventory curve, so the mark-to-market form made every sale a
            # loss in phi AND re-marked the unsold remainder downward
            # (measured: sell 60 melons, bank 12,192, phi falls 22,688).
            # That made holding and selling both punished, which is the
            # money~=0 equilibrium every wealth run has landed in.
            # S1[p, m] is the exclusive prefix sum of the unit-price table,
            # so proceeds for dumping q units from inventory index a are
            # exactly S1[p, a+q] - S1[p, a] — the same table the market
            # resolver uses, so phi agrees with the engine by construction.
            # Shed stock and standing yield of one product are valued as a
            # single block; they compete for the same curve.
            ylf = self.yieldu.to(torch.float64)
            # SAFE stock (shed + carried) vs TILE-BOUND (standing yields,
            # pending climb, stream premium). Tile goods can be destroyed
            # (runaway, cap overflow) and pay nothing at harvest/pickup when
            # valued at par -- phi_tile_discount < 1 prices that risk and
            # makes the move to safety a same-step positive. Shed keeps the
            # top of the curve (best prices); tile value is the marginal
            # remainder of the same walk, so the two never double-count.
            qty = self.shed[:, :, :NP].to(torch.float64) + carried[:, :, :NP]
            tq = torch.zeros_like(qty)
            pyield = ylf if tile_frac is None else ylf * tile_frac
            tq.scatter_add_(2, crop.clamp(0, NP - 1),
                            torch.where(is_plant, pyield,
                                        torch.zeros_like(ylf)))
            if crop_fwd is not None:
                tq.scatter_add_(2, crop.clamp(0, NP - 1), crop_fwd)
            tq.scatter_add_(2, aprod.clamp(0, NP - 1),
                            torch.where(is_anim, ylf, torch.zeros_like(ylf)))
            tq.scatter_add_(2, aprod.clamp(0, NP - 1), pend)
            if stream is not None:
                tq.scatter_add_(2, aprod.clamp(0, NP - 1), stream)
            if manure is not None:
                # own product index: manure competes on the FERTILIZER book,
                # not on the animal's milk/egg/wool book
                tq.scatter_add_(2, torch.full_like(crop, FERT), manure)
            stride = self.S1.shape[1]
            hi = stride - 1
            a = (self.minv - self.tab_lo).unsqueeze(1).expand(-1, P, -1)
            lo_i = a.clamp(0, hi)
            pid = torch.arange(NP, device=qty.device).view(1, 1, NP) * stride
            flat = self.S1.reshape(-1)

            def liq(q):
                # totals are fractional (pending/stream are pro-rated), so
                # the walk interpolates the last step: S1 is a prefix sum of
                # unit prices, and a fraction of a unit is worth that
                # fraction of the price at that position.
                whole = q.floor()
                frac = q - whole
                hi_i = (a + whole.long()).clamp(0, hi)
                nxt_i = (a + whole.long() + 1).clamp(0, hi)
                w = flat[pid + hi_i] - flat[pid + lo_i]
                w = w + frac * (flat[pid + nxt_i] - flat[pid + hi_i])
                return w.sum(-1)

            w_all = liq(qty + tq)
            if self.phi_tile_discount < 1.0:
                w_safe = liq(qty)
                phi += w_safe + self.phi_tile_discount * (w_all - w_safe)
            else:
                phi += w_all
        else:
            kappa = self.phi_tile_discount
            phi += ((self.shed[:, :, :NP].to(torch.float64) + carried[:, :, :NP])
                    * price.unsqueeze(1)).sum(-1)
            cprice = price.unsqueeze(1).expand(-1, P, -1) \
                .gather(2, crop.clamp(0, NP - 1) * 0 + crop).to(torch.float64)
            py = self.yieldu.to(torch.float64)
            if tile_frac is not None:
                py = py * tile_frac
            phi += kappa * torch.where(
                is_plant, py * cprice, torch.zeros_like(seedc)).sum(-1)
            if crop_fwd is not None:
                phi += kappa * (crop_fwd * cprice).sum(-1)
            aprice = price.unsqueeze(1).expand(-1, P, -1) \
                .gather(2, aprod).to(torch.float64)
            phi += kappa * torch.where(
                is_anim, (self.yieldu.to(torch.float64) + pend) * aprice,
                torch.zeros_like(acost)).sum(-1)
            if stream is not None:
                phi += kappa * (stream * aprice).sum(-1)
            if manure is not None:
                phi += kappa * (manure
                                * price[:, FERT].view(-1, 1, 1)).sum(-1)
        if self.value_land:
            land_val = self.land_value.gather(0, self.quads.reshape(-1)) \
                .reshape_as(phi)
            phi += land_val
            cap_acc += land_val
        assets = phi
        if melt and self.phi_terminal_zero:
            # NO MELT. Everything phi values by PRODUCTION -- animals, crops,
            # seeds, land -- already reaches zero on its own at the bell,
            # because each stream is gated on whether what it prices can still
            # arrive and be sold. The only thing left standing is produce you
            # harvested and did not sell, and that the game scores at nothing.
            # So the whole terminal rule is one line: drop it on the last step
            # rather than taxing held stock all season, which would punish the
            # end-game scarcity selling the ladder's best games live on.
            rem = (self.episode_steps - 1 - self._step_t).clamp(min=0)
            return self.money + assets * (rem > 0).to(assets.dtype).view(-1, 1)
        if melt and self.econ_melt_turns > 0:
            # per-env: local turns remaining (differs under stagger)
            rem = (self.episode_steps - 1 - self._step_t).clamp(min=0).to(torch.float64)
            mw = (rem / self.econ_melt_turns).clamp(max=1.0).view(-1, 1)
            if self.econ_melt_exp != 1.0:
                # convex melt (exp < 1): assets keep most value through the
                # mid-game (tiny hold-drip -> hold-for-scarcity is credit-
                # viable) and the write-off concentrates in the final days,
                # where liquidation is same-day and inside the credit
                # horizon. Measured motive (2026-08-26): top ladder games
                # earn ~15k on day 27+ selling held stock into end-game
                # scarcity; the LINEAR melt's constant drip taxed exactly
                # that hold and taught continuous dumping instead.
                mw = mw.pow(self.econ_melt_exp)
            return self.money + assets * mw
        return self.money + assets

    def _phi_raw(self):
        """Unmelted total wealth: money + assets at full value, any turn."""
        return self._phi(melt=False)

    def _price_of(self, item, inv):
        """Price of `item` [N,P] at inventory `inv` [N,P]."""
        base = self.m_base.gather(0, item.view(-1)).view_as(item).to(torch.float64)
        T = self.m_T.gather(0, item.view(-1)).view_as(item)
        bamp = self.m_bamp.gather(0, item.view(-1)).view_as(item)
        aamp = self.m_aamp.gather(0, item.view(-1)).view_as(item)
        bf = self.m_bfunc.gather(0, item.view(-1)).view_as(item)
        af = self.m_afunc.gather(0, item.view(-1)).view_as(item)
        dlt = (10_000 - inv).to(torch.float64)
        below = dlt > 0
        xx = dlt.abs()
        price = torch.where(below, base + bamp * self._shape(bf, xx, T),
                            base - aamp * self._shape(af, xx, T))
        return torch.round(price).clamp(min=1).to(torch.long)

    def _spawn_hands(self, mask):
        """Spawn one hand per (env,player) in mask at least-occupied shed tile (NWSE ties)."""
        occ = torch.zeros(self.N, P, 4, dtype=torch.long, device=self.device)
        active_u = torch.arange(U, device=self.device).view(1, 1, U) \
            < (1 + self.n_hands).unsqueeze(-1)
        for si, tile in enumerate(SHED_TILES):
            occ[:, :, si] = ((self.pos == tile) & active_u).sum(-1)
        # argmin with NWSE tie-break: subtract tiny priority via stable argsort
        choice = torch.argsort(occ, dim=-1, stable=True)[:, :, 0]
        tile = self.shed_tiles.gather(0, choice.view(-1)).view(self.N, P)
        slot = (1 + self.n_hands).clamp(max=U - 1)
        newpos = self.pos.gather(2, slot.unsqueeze(-1)).squeeze(-1)
        newpos = torch.where(mask, tile, newpos)
        self.pos.scatter_(2, slot.unsqueeze(-1), newpos.unsqueeze(-1))
        self.n_hands += mask.long() * (self.n_hands < U - 1).long()

    # ----------------------------------------------------------- end of day

    def _weed_tiles(self, mask):
        # in-place ONLY: env_graphs replay + eager fallback share storage —
        # a rebind here would silently divorce them
        self.kind.masked_fill_(mask, K_WEED)
        for f in (self.crop, self.animal, self.day0, self.yieldu, self.consec, self.bonus):
            f.masked_fill_(mask, 0)
        self.fert_until.masked_fill_(mask, -1)
        self.lifespan.masked_fill_(mask, -1)
        for f in (self.tended, self.cared, self.fert_avail):
            f.masked_fill_(mask, False)

    def _end_of_day(self, day, events):
        N, d = self.N, self.device
        next_day = day + 1                       # [N] per-env local day
        nd3 = next_day.view(N, 1, 1)
        day3 = day.view(N, 1, 1)
        plant = self.kind == K_PLANT
        watered = self.tended & plant
        # in-place copy_ everywhere below: _end_of_day runs eager while the
        # env_graphs replays hold pointers into the same state storage
        self.consec.copy_(torch.where(plant,
                                      torch.where(watered, torch.zeros_like(self.consec),
                                                  self.consec + 1), self.consec))
        to_weed = plant & (self.consec >= 2)
        alive = plant & ~to_weed
        # ongoing production (before weeding overwrite, matching engine order:
        # engine weeds first then continues loop — weeded tiles skip production)
        crop = self.crop.clamp(0, NC - 1)
        ongoing = self.c_ongoing.gather(0, crop.view(-1)).view(N, P, G) & alive
        first = self.c_first.gather(0, crop.view(-1)).view(N, P, G)
        intv = self.c_int.gather(0, crop.view(-1)).view(N, P, G)
        maxy = self.c_maxy.gather(0, crop.view(-1)).view(N, P, G)
        dsf = nd3 - self.day0 - first
        prod = ongoing & (dsf >= 0) & (dsf % intv == 0)
        count = dsf.div(intv, rounding_mode="floor") + 1
        prod = prod & (count <= maxy)
        fert = watered & (self.fert_until >= day3)
        add = torch.where(fert, 2, 1)
        self.yieldu.copy_(torch.where(prod, torch.minimum(maxy, self.yieldu + add),
                                      self.yieldu))
        life_new = ((next_day + 1) * 24).view(N, 1, 1).expand_as(self.lifespan)
        self.lifespan.copy_(torch.where(prod & (count == maxy), life_new,
                                        self.lifespan))
        self._weed_tiles(to_weed)
        self.tended &= ~plant                                   # reset watered_today

        anim = self.animal > 0
        fed = self.tended & anim                                 # (tended still holds fed flag)
        # note: plants' tended already cleared; animals' not yet
        fed = anim & self.tended
        self.consec.copy_(torch.where(anim,
                                      torch.where(fed, torch.zeros_like(self.consec),
                                                  self.consec + 1), self.consec))
        escape = anim & (self.consec >= 2)
        self.animal.masked_fill_(escape, 0)
        for f in (self.day0, self.yieldu, self.consec, self.bonus):
            f.masked_fill_(escape, 0)
        for f in (self.tended, self.cared, self.fert_avail):
            f.masked_fill_(escape, False)
        anim = self.animal > 0
        ai = (self.animal - 1).clamp(0, NA - 1)
        afirst = self.a_first.gather(0, ai.view(-1)).view(N, P, G)
        aint = self.a_int.gather(0, ai.view(-1)).view(N, P, G)
        amax = self.a_maxheld.gather(0, ai.view(-1)).view(N, P, G)
        dsf = nd3 - self.day0 - afirst
        prod = anim & (dsf >= 0) & (dsf % aint == 0)
        bns = torch.where(fed & prod, self.bonus, torch.zeros_like(self.bonus))
        self.yieldu.copy_(torch.where(prod, torch.minimum(amax, self.yieldu + 1 + bns),
                                      self.yieldu))
        self.bonus.masked_fill_(prod, 0)
        self.bonus += (anim & self.cared & fed).long()
        self.fert_avail |= anim
        self.tended &= ~anim
        self.cared &= ~anim

        # weeds (exogenous or internal)
        if events is not None and "weeds" in events:
            wmask = events["weeds"].to(d) & (self.kind == K_EMPTY)
        elif self.event_source == "internal":
            wmask = (torch.rand(N, P, G, generator=self.gen, device=d) < self.weed_chance) \
                & (self.kind == K_EMPTY)
        else:
            wmask = torch.zeros(N, P, G, dtype=torch.bool, device=d)
        self._weed_tiles(wmask)                  # sets K_WEED in place

        # inventory dump (fixed slot-major, item-major order; overflow
        # discarded). Closed form over the flattened [U*NI] sequence.
        flat_inv = self.uinv.reshape(N, P, U * NI)
        room0 = (self.shed_capacity - self.shed.sum(-1)).clamp(min=0)
        cum_prev = flat_inv.cumsum(-1) - flat_inv
        take = torch.minimum(flat_inv, (room0.unsqueeze(-1) - cum_prev).clamp(min=0))
        take = take.clamp(min=0).reshape(N, P, U, NI)
        self.shed += take.sum(2)
        self.uinv.zero_()

        self.pos[:] = -1
        self.pos[:, :, 0] = SPAWN_TILE
        self.n_hands.zero_()
        self.hires_today.zero_()

        # shop unlock (per-env gate: local day differs under stagger). The
        # synced path keeps its python fast-exit so the RNG draw cadence — and
        # thus parity with recorded event streams — is unchanged.
        unlock = (next_day > 0) & (next_day % 3 == 0)             # [N]
        nd_py = self.t // 24 + 1                  # synced: python, no sync
        if self.stagger or (nd_py > 0 and nd_py % 3 == 0):
            total = self.shops.sum(-1)
            if events is not None and "shop" in events:
                draw = events["shop"].to(d)
            elif self.event_source == "internal":
                draw = torch.randint(0, len(SHOPS), (N,), generator=self.gen, device=d)
            else:
                draw = torch.full((N,), -1, dtype=torch.long, device=d)
            ok = (total < 8) & (draw >= 0) & unlock
            add = torch.zeros_like(self.shops)
            add.scatter_(1, draw.clamp(min=0).unsqueeze(-1), ok.long().unsqueeze(-1))
            self.shops += add

    # ------------------------------------------------------------------- obs

    def _compile_works(self):
        """torch.compile raises at first call, not at wrap time — probe it."""
        try:
            torch.compile(lambda x: x * 2 + 1)(torch.ones(4, device=self.device))
            return True
        except Exception as e:
            print(f"env compile unavailable ({type(e).__name__}), eager env")
            return False

    def capture_step_graphs(self, warmup=3):
        """Capture non-boundary turns as TWO CUDA graphs and enable the
        graphed fast path in step().

          G1 = _step_core            (reads the device clock @ t)
          G2 = _post_step_tensors    (rewards + obs/mask encode @ t+1)

        Between replays only the python clock advance + _sync_clock's small
        H2D fills run. Day-boundary turns (weed/shop RNG, different kernel
        schedule) and the terminal turn fall back to the eager path, which
        writes the same static buffers — one semantics, two speeds.

        Requirements: market_mode='static' (sync-free fixed schedule), the
        EAGER path (manual capture and inductor-compiled regions don't mix),
        static buffers. Capture runs warmup+capture on live state, then
        reset()s — call right after construction. Auto-reset keeps captured
        pointers valid: _reset_envs writes strictly in place.
        """
        assert self.env_graphs, "construct with env_graphs=True"
        rows = self.rows
        z = lambda n: torch.zeros(rows, n, dtype=torch.long, device=self.device)
        self._graph_actions = {
            "unit_op": torch.full((rows, spec.MAX_UNITS), spec.OP_PASS,
                                  dtype=torch.long, device=self.device),
            "unit_qty": z(spec.MAX_UNITS), "sell": z(NP), "buy": z(2),
            "buy_seed": z(NC), "buy_animal": z(NA), "hire": z(1), "land": z(1),
        }
        self._observe()                        # allocate static obs/mask buffers
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(warmup):
                self._step_core(self._graph_actions)
                self.t += 1
                self._sync_clock()
                self._post_step_tensors()
        torch.cuda.current_stream().wait_stream(s)
        g1 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g1):
            self._step_core(self._graph_actions)
        self.t += 1
        self._sync_clock()
        g2 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g2):
            self._post_step_tensors()
        self._g1, self._g2 = g1, g2
        self.reset()                           # clean state; pointers survive
        return self

    def _sync_clock(self):
        """Refresh the device-side clock tensors from the python step counter.

        Hour phase is GLOBAL in both modes (stagger offsets are whole days);
        local step/day are per-env tensors. In stagger mode local step 719 is
        the idle pad step: the env sits fresh for one turn (clock shown as 0)
        so the 720-period never drifts against the 24-hour phase."""
        t = self.t
        hour = t % 24
        if self.stagger:
            lt = (t + self.ep_off) % 720
            torch.eq(lt, 719, out=self._idle)
            lt = torch.where(self._idle, torch.zeros_like(lt), lt)
            self._step_t.copy_(lt)
        else:
            self._step_t.fill_(t)
        self._day_t.copy_(self._step_t // 24)
        self._gate[0] = 1 if t % 4 == 0 else 0
        self._gate[1] = 1 if t % 24 == 0 else 0
        ltf = self._step_t.float()
        self._clock[:, 0] = ltf / 720.0
        self._clock[:, 1] = self._day_t.float() / 30.0
        self._clock[:, 2] = hour / 24.0
        self._clock[:, 3] = math.sin(2 * math.pi * hour / 24.0)
        self._clock[:, 4] = math.cos(2 * math.pi * hour / 24.0)
        self._clock[:, 5] = (self.episode_steps - 1 - self._step_t).float() / 720.0

    def _encoder(self):
        if self._enc_fn is None:
            if self.obs_mode == "v2":
                from .spec import encode_joint_masks2 as fn
            elif self.obs_mode == "joint":
                from .net import encode_joint_masks as fn
            else:
                from .torch_obs import encode_obs_masks as fn
            if self._compile_obs:
                try:
                    fn = torch.compile(fn)
                except Exception as e:
                    print(f"obs compile unavailable, eager encoder: {e}")
            self._enc_fn = fn
        return self._enc_fn

    def _snap_public(self):
        return dict(yieldu=self.yieldu.clone(), kind=self.kind.clone(),
                    animal=self.animal.clone(), tended=self.tended.clone(),
                    funtil=self.fert_until.clone(),
                    favail=self.fert_avail.clone(), pos=self.pos.clone(),
                    minv=self.minv.clone(), life=self.lifespan.clone(),
                    step=self._step_t.clone(), crop=self.crop.clone(),
                    hold=(self.shed[:, :, :NP]
                          + self.uinv[:, :, :, :NP].sum(2)).float())

    def _track_public(self):
        """Advance the opponent-holdings estimate by one step.

        Uses ONLY information a deployed seat has: the opponent's public
        board (production events, feed/fertilise flags), the market ledger
        (d(minv) + the deterministic town drain), and the seat's own true
        flows. Validated against ground truth in scripts/infer_probe.py:
        64% of hidden stock recovered, wheat 87%. Envs reset since the last
        call are skipped (their estimate was re-initialised by the reset).
        Eager-path only: env_graphs would replay past this python.
        """
        if self._pub_prev is None:
            self._pub_prev = self._snap_public()
            self._track_reset.fill_(False)
            return
        pv = self._pub_prev
        N, d = self.N, self.device
        ok = ~self._track_reset

        # board production: yieldu decreases, minus reconstructible decay,
        # gated on a unit present and the tile not dying to weed
        dy = (pv["yieldu"] - self.yieldu).clamp(min=0).float()
        # The snapshot was taken after the clock advanced to the step that
        # has now executed, so pv["step"] IS that step's index: decay used
        # `st >= lifespan` with st = pv["step"] (fixed 2026-09-08; the old
        # +1 flipped the every-other-step parity).
        st_now = pv["step"].view(N, 1, 1)
        decay = ((pv["kind"] == K_PLANT) & (pv["life"] >= 0)
                 & (st_now >= pv["life"])
                 & ((st_now - pv["life"]) % 2 == 0)).float()
        dy = (dy - decay).clamp(min=0)
        ar = torch.arange(G, device=d)
        near = ((pv["pos"].unsqueeze(-1) == ar).any(2)
                | (self.pos.unsqueeze(-1) == ar).any(2))
        dead = (((pv["animal"] > 0) & (self.animal == 0))
                | ((pv["kind"] == K_PLANT) & (self.kind == K_WEED)))
        take = dy * (near & ~dead).float()
        pidx = torch.where(pv["kind"] == K_PLANT,
                           self._crop2p[pv["crop"].clamp(0, NC - 1)],
                           self._anim2p[(pv["animal"] - 1).clamp(0, NA - 1)])
        prod = torch.zeros(N, P, NP, device=d)
        prod.scatter_add_(2, pidx.reshape(N, P, -1), take.reshape(N, P, -1))
        # manure collection, and the two CONSUMPTION flows that are visible
        # as public flag flips: FEED burns 1 WHEAT (fed_today), FERTILIZE
        # burns 1 FERT (fertilized_until_day)
        prod[:, :, FERT] += (pv["favail"] & ~self.fert_avail
                             & near).float().sum(-1)
        prod[:, :, WHEAT] -= ((pv["animal"] > 0) & ~pv["tended"]
                              & self.tended).float().sum(-1)
        prod[:, :, FERT] -= ((pv["kind"] == K_PLANT)
                             & (self.fert_until > pv["funtil"])).float().sum(-1)

        # exact market ledger: d(minv) + deterministic public drain. The
        # drain that moved minv belongs to the step that just executed,
        # t - 1 (self._gate already holds the NEXT step's gates because
        # _sync_clock ran before _observe). Fixed 2026-09-08: with the next
        # step's gates the estimate carried a phantom 2-5 units per product
        # under an 8-shop town (measured 1.30 units mean error vs 0.03).
        # The hour is global in both clock modes, so python ints suffice.
        t_prev = self.t - 1
        g4 = 1.0 if t_prev % 4 == 0 else 0.0
        g24 = 1.0 if t_prev % 24 == 0 else 0.0
        drain = (self.shops.float() @ self.shop_demand.float()) * g4 \
            + self.center_demand.float() * g24
        net_total = (self.minv - pv["minv"]).float() + drain

        # own true net flow (a deployed seat knows its own private state)
        hold = (self.shed[:, :, :NP] + self.uinv[:, :, :, :NP].sum(2)).float()
        own_net = prod - (hold - pv["hold"])
        # Only the part of my outflow the LEDGER could see may be taken off
        # it. Two engine rules move my stock without moving minv: sells once
        # the price is at the floor (inventory stops accruing there, :493)
        # and the midnight shed-overflow discard (:2712). Subtracting my full
        # outflow on those steps manufactures a negative opponent sale, which
        # the update books as opponent PRODUCTION. Measured on the u2000
        # log_nosign policy (2026-09-13): +46 units/game of phantom opponent
        # stock from floor sales and +7 from the overflow, the drift reaching
        # +60 by day 29 on a true level of ~63. Half of that is my own
        # outflow leaking; capping it at what registered removes that half.
        # Their half is unobservable. Applied only where those rules act,
        # so ordinary steps keep exact attribution (a same-step opponent
        # BUY of the product I sell would otherwise be lost). Every input is
        # public or mine, so the deployed seat computes the same thing.
        at_floor = self.prices() <= 1                                # [N,NP]
        dumped = torch.full_like(at_floor, t_prev % 24 == 23)        # discard ran
        blind = ((own_net > 0) & (at_floor | dumped).unsqueeze(1))
        if not self.track_visible_cap:
            blind = torch.zeros_like(blind)          # the pre-2026-09-13 tracker
        own_vis = torch.where(
            blind, torch.minimum(own_net, net_total.unsqueeze(1).clamp(min=0)),
            own_net)
        okf = ok.view(N, 1).float()
        self.opp_sell.mul_(self.opp_sell_decay)
        for s_ in (0, 1):
            # units they put INTO the market this step: the public ledger
            # minus the part of my own outflow that registered in it
            sold = (net_total - own_vis[:, s_]).clamp(min=0.0)
            self.opp_sell[:, s_] += okf.squeeze(1).unsqueeze(-1) * (
                (1.0 - self.opp_sell_decay) * sold)
            self.opp_est[:, s_] += okf * (
                prod[:, 1 - s_] - (net_total - own_vis[:, s_]))
        self.opp_est.clamp_(min=0.0)

        self._pub_prev = self._snap_public()
        self._track_reset.fill_(False)

    def _observe(self):
        self._track_public()
        obs, masks = self._encoder()(self)
        if not self.static_buffers:
            return obs, masks
        # copy into persistent buffers: stable addresses (CUDA-graph friendly)
        # and no per-turn allocator churn
        if self._obs_buf is None:
            self._obs_buf = {k: torch.empty_like(v) for k, v in obs.items()}
            self._mask_buf = {k: torch.empty_like(v) for k, v in masks.items()}
        for k, v in obs.items():
            self._obs_buf[k].copy_(v)
        for k, v in masks.items():
            self._mask_buf[k].copy_(v)
        return self._obs_buf, self._mask_buf

    # ------------------------------------------------- parity state export

    def export_state(self, e):
        """Env e -> python dicts in kfarm.engine format (for parity diffing)."""
        farms, privates = [], []
        cl, al = spec.CROP_LIST, spec.ANIMAL_LIST
        for p in range(P):
            tiles = []
            for y in range(10):
                row = []
                for x in range(10):
                    g = y * 10 + x
                    k = int(self.kind[e, p, g])
                    if k == K_LOCKED:
                        row.append("LOCKED")
                    elif k == K_EMPTY:
                        row.append(None)
                    elif k == K_WEED:
                        row.append({"kind": "WEED"})
                    elif k == K_PLANT:
                        row.append({
                            "kind": "PLANT", "crop": cl[int(self.crop[e, p, g])],
                            "planted_day": int(self.day0[e, p, g]),
                            "watered_today": bool(self.tended[e, p, g]),
                            "consecutive_unwatered": int(self.consec[e, p, g]),
                            "yield_units": int(self.yieldu[e, p, g]),
                            "max_lifespan_step": int(self.lifespan[e, p, g]),
                            "fertilized_until_day": int(self.fert_until[e, p, g]),
                        })
                    else:
                        kindname = "COOP" if k == K_COOP else "PASTURE"
                        an = int(self.animal[e, p, g])
                        if an == 0:
                            row.append({"kind": kindname})
                        else:
                            row.append({
                                "kind": kindname, "animal": al[an - 1],
                                "placed_day": int(self.day0[e, p, g]),
                                "yield_units": int(self.yieldu[e, p, g]),
                                "consecutive_unfed": int(self.consec[e, p, g]),
                                "fed_today": bool(self.tended[e, p, g]),
                                "cared_today": bool(self.cared[e, p, g]),
                                "fertilizer_available": bool(self.fert_avail[e, p, g]),
                                "pending_care_bonus": int(self.bonus[e, p, g]),
                            })
                tiles.append(row)
            nh = int(self.n_hands[e, p])
            farms.append({
                "money": float(self.money[e, p]),
                "tiles": tiles,
                "farmer": [int(self.pos[e, p, 0]) % 10, int(self.pos[e, p, 0]) // 10],
                "hands": [[int(self.pos[e, p, 1 + h]) % 10, int(self.pos[e, p, 1 + h]) // 10]
                          for h in range(nh)],
                "unlocked_quadrants": ["NW", "NE", "SW", "SE"][:int(self.quads[e, p])],
                "hires_today": int(self.hires_today[e, p]),
            })
            privates.append({
                "shed": {item: int(self.shed[e, p, i]) for i, item in enumerate(spec.CARRYABLE)},
                "seeds": {c: int(self.seeds[e, p, ci]) for ci, c in enumerate(cl)},
                "inventories": [
                    {item: int(self.uinv[e, p, u, i]) for i, item in enumerate(spec.CARRYABLE)
                     if int(self.uinv[e, p, u, i]) > 0}
                    for u in range(1 + nh)
                ],
            })
        market = {"inventory": {p_: int(self.minv[e, i]) for i, p_ in enumerate(PRODUCTS)},
                  "prices": {p_: int(self.prices()[e, i]) for i, p_ in enumerate(PRODUCTS)}}
        shop_names = sorted(SHOPS)
        town = []
        for i, s in enumerate(shop_names):
            town += [s] * int(self.shops[e, i])
        return {"farms": farms, "privates": privates, "market": market,
                "town": sorted(town)}

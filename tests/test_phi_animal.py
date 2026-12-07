"""Behavioural contract of the tiered animal stream and the manure stream.

Direct state pokes, no policy. Each test pins one property that the engine
forces on us, so a regression shows up as a broken invariant rather than as
a slow training curve three days later.

The two things under test both come from reading the nightly block:

  prod = anim & (dsf >= 0) & (dsf % aint == 0)      # NOT gated on fed
  bns  = where(fed & prod, bonus, 0)                # bonus needs fed
  bonus.masked_fill_(prod, 0)                       # and is wiped either way
  bonus += (anim & cared & fed)                     # banks on care AND feed
  fert_avail |= anim                                # every night, no gate

so base output is unconditional on feeding, the care bonus is conditional on
it every single night, and manure is unconditional and was worth more than
the milk.
"""

import sys

import torch

sys.path.insert(0, ".")

from kfarm.rl import spec
from kfarm.rl.torch_env import (TorchVecEnv, FERT, K_EMPTY, K_PASTURE)

COW = spec.ANIMAL_LIST.index("COW")
GOOSE = spec.ANIMAL_LIST.index("GOOSE")
SHEEP = spec.ANIMAL_LIST.index("SHEEP")
MILK = spec.PRODUCT_LIST.index("MILK")


def mk(**kw):
    kw.setdefault("phi_stream_beta", 1.0)
    env = TorchVecEnv(1, device="cpu", obs_mode="v2", market_mode="fast",
                      compile_unit=False, compile_obs=False,
                      compile_step=False, phi_liquid=True, **kw)
    env.reset()
    return env


def at_day(env, day):
    env._day_t.fill_(day)
    env._step_t.fill_(day * 24)


def place(env, animal=COW, tile=None, day0=0, consec=0, cared=True,
          fed=True, bonus=0, held=0, fert=False):
    t = tile if tile is not None else int(
        (env.kind[0, 0] == K_EMPTY).nonzero()[0])
    env.kind[0, 0, t] = K_PASTURE
    env.animal[0, 0, t] = animal + 1
    env.day0[0, 0, t] = day0
    env.consec[0, 0, t] = consec
    env.cared[0, 0, t] = cared
    env.tended[0, 0, t] = fed
    env.bonus[0, 0, t] = bonus
    env.yieldu[0, 0, t] = held
    env.fert_avail[0, 0, t] = fert
    return t


def phi(env):
    return env._phi(melt=False)[0, 0].item()


# --------------------------------------------------------------- regression

def test_defaults_unchanged():
    """Both knobs off must reproduce the old phi bit for bit — four runs are
    live on the old numbers and must stay comparable."""
    for day in (0, 7, 15, 26):
        a, b = mk(), mk(phi_stream_tiers=False, phi_manure_beta=0.0)
        for e in (a, b):
            at_day(e, day)
            place(e, day0=0, bonus=2, held=1, fert=True)
        assert abs(phi(a) - phi(b)) < 1e-9, day


def test_tiers_off_still_gates_everything_on_feeding():
    """The OLD behaviour, kept for the live runs: one unfed night zeroes the
    whole forward stream, base included."""
    at, un = mk(), mk()
    for e, c in ((at, 0), (un, 1)):
        at_day(e, 4)
        place(e, consec=c)
    assert phi(at) - phi(un) > 900, (phi(at), phi(un))


# ------------------------------------------------------- per-turn ramp

def ramp(animal, day, hour, cost):
    """Value of the animal above its purchase cost, with both forward
    streams off, i.e. the progress-toward-next-delivery term alone."""
    e = mk(phi_stream_beta=0.0, phi_manure_beta=0.0)
    e._day_t.fill_(day)
    e._step_t.fill_(day * 24 + hour)
    place(e, animal=animal, day0=0, cared=False)
    return phi(e) - float(e.money[0, 0]) - cost


def test_progress_moves_every_turn():
    """Rewards are per turn, so an approaching payout must pay on every turn,
    not once at midnight. The day-granular form was flat for all 24."""
    for animal, cost in ((GOOSE, 300), (COW, 400), (SHEEP, 500)):
        vals = [ramp(animal, 12, h, cost) for h in range(0, 24, 4)]
        assert all(b > a for a, b in zip(vals, vals[1:])), (animal, vals)


def test_progress_starts_from_zero_after_a_delivery():
    """A cow placed on day 0 delivers at the midnight ENDING day 7 (engine:
    next_day - placed_day - first == 0 with next_day = 8) and every 2 days
    after; the morning after a delivery it must be at the START of the next
    48-turn cycle, not half way. (Until 2026-09-08 phi had this a day late.)"""
    assert ramp(COW, 8, 0, 400) < 1e-9
    assert ramp(COW, 9, 0, 400) > 0           # half way, one day in
    assert ramp(COW, 10, 0, 400) < 1e-9       # the next delivery just landed


def test_short_interval_animal_still_ramps():
    """A goose delivers daily. Measured in whole days its distance-to-payout
    is always zero, so it was pinned at full for its entire life and an
    approaching delivery paid nothing."""
    lo, hi = ramp(GOOSE, 12, 0, 300), ramp(GOOSE, 12, 23, 300)
    assert lo < 1e-9, lo
    assert hi > 40, hi


def test_ramp_is_continuous_across_the_delivery():
    """Last turn before the payout and first turn after must not jump: the
    progress term hands off to the delivered goods."""
    before = ramp(COW, 9, 23, 400)            # delivery lands tonight
    after = ramp(COW, 10, 0, 400)
    delivered = mk(phi_stream_beta=0.0, phi_manure_beta=0.0)
    delivered._day_t.fill_(10)
    delivered._step_t.fill_(10 * 24)
    t = place(delivered, day0=0, cared=False)
    delivered.yieldu[0, 0, t] = 1                 # the unit that just landed
    got = phi(delivered) - float(delivered.money[0, 0]) - 400
    assert after < before                          # the ramp did reset
    assert abs(got - before) < 0.35 * before, (before, got)


# ------------------------------------------------------------ the base tier

def test_the_delivery_count_survives_a_missed_feed():
    """`prod` is pure day arithmetic on a living animal, so the remaining
    deliveries do not depend on feeding. A missed feed costs only the NEXT
    delivery's banked improvement, never the count itself."""
    miss = mk(phi_stream_tiers=True)
    at_day(miss, 4)
    place(miss, consec=1, bonus=3)
    assert phi(miss) - float(miss.money[0, 0]) > 700     # count intact
    fed = mk(phi_stream_tiers=True)
    at_day(fed, 4)
    place(fed, consec=0, bonus=3)
    assert phi(fed) > phi(miss)                          # improvement lost


def test_a_live_bank_counts_whether_or_not_fed_yet_today():
    """phi reflects engine state, it does not anticipate. The bank is real
    produce sitting in `self.bonus`; it is cashed if the animal is fed on the
    delivery night and wiped by the engine either way. Zeroing it because the
    animal has not been fed YET invents a failure that has not happened -- the
    animal may still be fed later today."""
    # day 11 = a delivery day for a day-0 cow (ends of days 7, 9, 11): the
    # ramp is climbing toward tonight's payout, so the bank is visible.
    for fed in (True, False):
        a = mk()
        at_day(a, 11)
        place(a, fed=fed, cared=False, bonus=0)
        b = mk()
        at_day(b, 11)
        place(b, fed=fed, cared=False, bonus=3)
        assert phi(b) - phi(a) > 100, (fed, phi(b) - phi(a))


def test_doing_the_daily_chores_is_worth_exactly_nothing():
    """`cared` and `tended` clear at every midnight, so gating on them made a
    farm where NOTHING went wrong fall and recover by the full failure amount
    daily (measured: a 2332 swing against a 2125 real failure). Maintenance
    must be free; the signal is the absence of a drop."""
    def herd(n, cared, fed):
        e = mk(phi_stream_tiers=True, phi_manure_beta=1.0)
        at_day(e, 10)
        base = phi(e)
        for t in [int(x) for x in (e.kind[0, 0] == K_EMPTY).nonzero()[:n]]:
            place(e, tile=t, day0=2, bonus=2, cared=cared, fed=fed)
        return phi(e) - base
    for n in (1, 5):
        assert abs(herd(n, True, True) - herd(n, False, False)) < 1e-9, n


def test_forward_bonus_hangs_on_persistent_state_only():
    """`consec` persists through the day, so an animal that is on track keeps
    its forward bonus all day whether or not today's chores are done yet, and
    an animal that actually lapsed loses it even with today's chores done.
    The drop lands at the night boundary, where the failure really happens."""
    on = mk(phi_stream_tiers=True)
    at_day(on, 4)
    place(on, consec=0, cared=False, fed=False, bonus=3)  # chores not done yet
    off = mk(phi_stream_tiers=True)
    at_day(off, 4)
    place(off, consec=1, cared=True, fed=True, bonus=3)   # done, but lapsed
    assert phi(on) - phi(off) > 200, (phi(on), phi(off))


def test_base_tier_is_bonus_blind():
    """A banked bonus must not leak into the base tier: with the animal
    unfed, changing `bonus` may only move phi through `pend`, which is
    prog-scaled and zero at placement."""
    a = mk(phi_stream_tiers=True)
    at_day(a, 0)
    place(a, day0=0, consec=1, bonus=0)
    b = mk(phi_stream_tiers=True)
    at_day(b, 0)
    place(b, day0=0, consec=1, bonus=5)
    assert abs(phi(a) - phi(b)) < 1e-9      # prog == 0 at placement


# ----------------------------------------------------------- the bonus tier

def test_the_improvement_is_gated_on_feeding():
    """What a missed feed SHOULD vaporise: the banked improvement on the next
    delivery, which the engine discards if the animal is unfed when it fires."""
    fed = mk(phi_stream_tiers=True)
    at_day(fed, 4)
    place(fed, consec=0, bonus=3)
    miss = mk(phi_stream_tiers=True)
    at_day(miss, 4)
    place(miss, consec=1, bonus=3)
    assert phi(fed) - phi(miss) > 200, (phi(fed), phi(miss))


def test_the_improvement_covers_only_the_next_delivery():
    """Deliberate: credit the NEXT delivery's banked improvement and nothing
    further out, because later ones need the animal kept cared and fed all the
    way there. The same rule fertiliser follows on crops. So the improvement
    must NOT scale with how many deliveries remain."""
    def imp(day):
        on = mk(phi_stream_tiers=True)
        at_day(on, day)
        place(on, day0=0, bonus=3)
        off = mk(phi_stream_tiers=True)
        at_day(off, day)
        place(off, day0=0, bonus=0)
        return phi(on) - phi(off)
    early, late = imp(10), imp(20)        # ~10 deliveries left vs ~5
    assert early > 0 and late > 0
    assert early < 2 * late, (early, late)   # flat-ish, not proportional


def test_the_count_does_scale_with_remaining_deliveries():
    """The count is the part that shrinks as the season runs out."""
    def cnt(day):
        e = mk(phi_stream_tiers=True)
        at_day(e, day)
        base = phi(e)
        place(e, day0=0)
        return phi(e) - base
    assert cnt(4) > 2 * cnt(24), (cnt(4), cnt(24))


def test_the_improvement_respects_the_hold_cap():
    """`pending = min(amax, yieldu + 1 + banked) - yieldu` -- produce already
    standing on the tile eats the room a bank would have filled, so the same
    bank is worth less on a full tile. A goose caps at 4 held, so with 3
    already there a bank of 3 can only deliver one more unit."""
    def imp(held):
        on = mk(phi_stream_tiers=True)
        at_day(on, 6)
        place(on, animal=GOOSE, day0=0, bonus=3, held=held)
        off = mk(phi_stream_tiers=True)
        at_day(off, 6)
        place(off, animal=GOOSE, day0=0, bonus=0, held=held)
        return phi(on) - phi(off)
    empty, nearly_full = imp(0), imp(3)
    assert empty > 0, empty
    assert nearly_full < empty, (empty, nearly_full)


def test_bonus_tier_dies_with_the_season():
    """No deliveries left -> no forward bonus, so nothing to close out."""
    e = mk(phi_stream_tiers=True)
    at_day(e, 29)
    t = place(e, day0=29)
    off = mk(phi_stream_tiers=True)
    at_day(off, 29)
    place(off, day0=29, consec=1)
    assert abs(phi(e) - phi(off)) < 1e-9


# ---------------------------------------------------------------- the manure

def test_manure_counts_the_unit_on_the_tile():
    """A collectible fertilizer standing on a tile is present produce and was
    invisible to phi."""
    has = mk(phi_manure_beta=1.0)
    at_day(has, 10)
    place(has, fert=True)
    hasnt = mk(phi_manure_beta=1.0)
    at_day(hasnt, 10)
    place(hasnt, fert=False)
    assert has.fert_avail[0, 0].any()
    assert phi(has) > phi(hasnt)


def test_manure_progress_accrues_within_the_day():
    """Once collected, phi climbs back toward tonight's refresh rather than
    jumping at midnight."""
    vals = []
    for hour in (0, 6, 12, 18):
        e = mk(phi_manure_beta=1.0)
        e._day_t.fill_(10)
        e._step_t.fill_(10 * 24 + hour)
        place(e, fert=False)
        vals.append(phi(e))
    assert vals == sorted(vals), vals
    assert vals[-1] - vals[0] > 0


def test_manure_stream_scales_with_nights_left():
    early = mk(phi_manure_beta=1.0)
    at_day(early, 2)
    place(early)
    late = mk(phi_manure_beta=1.0)
    at_day(late, 25)
    place(late)
    base_e = mk()
    at_day(base_e, 2)
    place(base_e)
    base_l = mk()
    at_day(base_l, 25)
    place(base_l)
    assert (phi(early) - phi(base_e)) > 3 * (phi(late) - phi(base_l))


def test_manure_is_gone_at_the_bell():
    e = mk(phi_manure_beta=1.0)
    at_day(e, 29)
    place(e, fert=False)
    off = mk()
    at_day(off, 29)
    place(off, fert=False)
    assert abs(phi(e) - phi(off)) < 1e-9


def test_manure_uses_the_fertilizer_book_not_the_milk_book():
    """Manure must compete on its own curve — pricing it as milk would make
    a cow's milk and its manure cannibalise each other."""
    e = mk(phi_manure_beta=1.0)
    at_day(e, 10)
    p0 = phi(e)
    place(e)
    gain_empty_book = phi(e) - p0
    f = mk(phi_manure_beta=1.0)
    at_day(f, 10)
    f.shed[0, 0, MILK] = 60           # flood the MILK book only
    p0 = phi(f)
    place(f)
    gain_milk_flooded = phi(f) - p0
    # milk terms are crushed by the flood; manure is not, so the placement
    # still pays a large fraction of the unflooded case
    assert gain_milk_flooded > 0.5 * gain_empty_book, (
        gain_empty_book, gain_milk_flooded)


def test_manure_saturates_across_a_herd():
    """Ten animals' manure is not ten times one animal's — same liquidation
    walk as every other good."""
    e = mk(phi_manure_beta=1.0)
    at_day(e, 6)
    tiles = [int(x) for x in (e.kind[0, 0] == K_EMPTY).nonzero()[:10]]
    prev = phi(e)
    first = last = None
    for i, t in enumerate(tiles):
        place(e, tile=t)
        cur = phi(e)
        if i == 0:
            first = cur - prev
        last = cur - prev
        prev = cur
    assert last < first, (first, last)


# ------------------------------------------------------- unbiasedness guard

def test_terminal_phi_is_money_under_the_melt():
    """Everything above rides on the melt reaching zero: at the last step phi
    must be money alone, or the objective pays for produce the game scores at
    nothing."""
    e = mk(phi_stream_tiers=True, phi_manure_beta=1.0,
           econ_melt_turns=720, econ_melt_exp=0.5)
    at_day(e, 29)
    e._step_t.fill_(e.episode_steps - 1)
    place(e, day0=20, held=4, fert=True, bonus=3)
    e.shed[0, 0, MILK] = 30
    e.seeds[0, 0, 0] = 12
    assert abs(e._phi()[0, 0].item() - float(e.money[0, 0])) < 1e-6


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    bad = 0
    for f in fns:
        try:
            f()
            print(f"  ok   {f.__name__}")
        except AssertionError as ex:
            bad += 1
            print(f"  FAIL {f.__name__}: {ex}")
    print(f"\n{len(fns) - bad}/{len(fns)} passed")
    sys.exit(1 if bad else 0)

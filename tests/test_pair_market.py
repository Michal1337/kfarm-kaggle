"""Property test: closed-form nasty-pair resolver vs the exact lockstep.

Reference = _lockstep_index with max_iter=1100 (runs to completion: aborts,
exhaustion and the solo continuation all happen inside the loop — the true
engine-faithful interleave). Candidate = _resolve_pair_mixed + the fast-path
leftover merge, exactly as _market_index_static now composes them.

All prices are integers, so the comparison demands EXACT equality on money,
shed, market inventory and sell stats.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from kfarm.rl import torch_env as te
from kfarm.rl.torch_env import TorchVecEnv, OT_SELL, OT_BUYP, NP

N = 256          # scenarios per batch
BATCHES = 8


def snap(env):
    return {k: getattr(env, k).clone() for k in
            ("money", "shed", "minv", "stat_sell_rev", "stat_sell_units")}


def restore(env, s):
    for k, v in s.items():
        getattr(env, k).copy_(v)


def diff(env, s):
    return {k: (getattr(env, k) - s[k]) for k in s}


def main():
    torch.manual_seed(0)
    env = TorchVecEnv(N, seed=5, obs_mode="joint", market_mode="static",
                      compile_step=False)
    env.reset()
    g = torch.Generator().manual_seed(11)
    P = 2
    worst = "OK"
    for batch in range(BATCHES):
        item = torch.randint(0, NP, (N,), generator=g)
        f = env.floor_idx.gather(0, item)
        # sweep regimes: deep floor, boundary, normal, deep normal
        delta = torch.tensor([-60, -25, -8, -3, -1, 0, 1, 2, 5, 15, 40, 80],
                             dtype=torch.long)[torch.randint(0, 12, (N,), generator=g)]
        env.minv.zero_()
        env.minv += 10_000                       # neutral elsewhere
        tgt = (env.tab_lo + f + delta).clamp(
            min=env.tab_lo + 2, max=env._tab_hi - 130)
        env.minv.scatter_(1, item.unsqueeze(1), tgt.unsqueeze(1))
        env.money.copy_(torch.randint(0, 4000, (N, P), generator=g).double())
        env.shed.zero_()
        stock = torch.randint(0, 101, (N,), generator=g)
        # seller stock on p0's shed for the sb case; buyers get random fill
        env.shed[:, 0].scatter_(1, item.unsqueeze(1), stock.unsqueeze(1))
        fill = torch.randint(0, 95, (N, P), generator=g)
        env.shed[:, :, NP] += fill               # animal slot: occupies room only
        env.stat_sell_rev.zero_()
        env.stat_sell_units.zero_()

        q = torch.randint(1, 101, (N, P), generator=g)
        it = item.unsqueeze(1).expand(N, P).contiguous()
        # half sb (p0 sells, p1 buys), half bb
        sb_rows = torch.arange(N) < N // 2
        ot = torch.where(sb_rows.unsqueeze(1),
                         torch.tensor([OT_SELL, OT_BUYP]).view(1, P),
                         torch.tensor([OT_BUYP, OT_BUYP]).view(1, P)).long()
        nasty = torch.ones(N, dtype=torch.bool)

        base = snap(env)

        # ---- reference: exact lockstep ----
        env._lockstep_index(ot.clone(), it.clone(), q.clone(), 1100)
        ref = diff(env, base)
        restore(env, base)

        # ---- candidate: closed form + fast leftover ----
        q_left = env._resolve_pair_mixed(ot.clone(), it.clone(), q.clone(), nasty)
        env._resolve_index_fast(ot.clone(), it.clone(), q_left)
        new = diff(env, base)
        restore(env, base)

        for k in ref:
            if not torch.equal(ref[k], new[k]):
                bad = (ref[k] != new[k]).nonzero()[:5]
                worst = "FAIL"
                print(f"batch {batch}: MISMATCH in {k} at rows {bad.tolist()[:5]}")
                for r in bad[:3]:
                    r0 = int(r[0])
                    print(f"  row {r0}: sb={bool(sb_rows[r0])} delta={int(delta[r0])} "
                          f"q={q[r0].tolist()} stock={int(stock[r0])} "
                          f"money={base['money'][r0].tolist()}")
                    print(f"    ref  {k}: {ref[k][r0].tolist() if ref[k].dim()>1 else ref[k][r0].item()}")
                    print(f"    new  {k}: {new[k][r0].tolist() if new[k].dim()>1 else new[k][r0].item()}")
    print(f"pair-market property test over {BATCHES * N} scenarios: {worst}")
    assert worst == "OK"


if __name__ == "__main__":
    main()

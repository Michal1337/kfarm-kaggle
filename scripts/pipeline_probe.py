"""Does the training pipeline learn a reward whose answer is known?

Runs the REAL trainer (rollout, buffer, GAE, PPO update) with the game reward
replaced per row by a synthetic one on a single head:
    avoid: r = -1 on every step the row's HEAD value is > 0, else 0
    seek:  r = +1 on every step the row's HEAD value is > 0, else 0
The reward is immediate, so any working pipeline drives P(head > 0) toward 0
(avoid) or up (seek) within a few dozen updates, whatever the critic knows.

Also checked on every rollout:
  * alignment: the stored reward at (t, row) is exactly the synthetic reward
    of the action stored at (t, row) -- rows and steps line up
  * boundaries: at every stored done the GAE advantage is exactly r - V (no
    bootstrap and no carry across a reset), and both seats of a game end on
    the same step

Usage: pipeline_probe.py --config cfg.yaml --head hire --mode avoid
                         [--init ckpt.pt] [--updates 40] [--envs 512]
"""
import argparse
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kfarm.rl.config import TrainConfig
from kfarm.rl.ppo import PPOTrainer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--head", default="hire")
    ap.add_argument("--mode", choices=("avoid", "seek"), default="avoid")
    ap.add_argument("--init", default=None, help="checkpoint to start from (default: random init)")
    ap.add_argument("--updates", type=int, default=40)
    ap.add_argument("--envs", type=int, default=512)
    ap.add_argument("--tag", default="probe")
    ap.add_argument("--floor", default="", help="explore floors, e.g. land_stage=0.004,animal_gate=0.003")
    a = ap.parse_args()

    cfg = TrainConfig.from_yaml(a.config)
    cfg.run_name = "_pipeline_%s" % a.tag
    run_dir = os.path.join(cfg.out_dir, cfg.run_name)
    shutil.rmtree(run_dir, ignore_errors=True)
    os.makedirs(run_dir, exist_ok=True)
    if a.init:
        shutil.copy(a.init, os.path.join(run_dir, "checkpoint_latest.pt"))
    e, p = cfg.env, cfg.ppo
    e.n_envs, e.n_envs_total = a.envs, None
    e.compile_unit = e.compile_obs = e.compile_step = False
    e.market_mode = "fast"
    p.horizon = 32
    p.minibatch_size, p.minibatch_global = 4096, None
    p.total_updates = a.updates + 1
    p.eval_every = p.checkpoint_every = 10 ** 9
    p.snapshot_every = 0
    p.compile = False
    p.collect_graphs = False
    p.teacher_kl_coef = 0.0
    p.eval_ref_path = ""
    p.warmup_updates = 5
    if a.floor:
        p.explore_floor = {k: float(v) for k, v in (kv.split("=") for kv in a.floor.split(","))}
    tr = PPOTrainer(cfg)
    H = a.head
    sign = -1.0 if a.mode == "avoid" else 1.0
    env = tr.env
    real_step = env.step

    def step(actions, *args, **kw):
        obs, masks, r, d, info = real_step(actions, *args, **kw)
        hit = (actions[H].reshape(r.shape[0], -1)[:, 0] > 0).to(r.dtype)
        return obs, masks, sign * hit, d, info

    env.step = step
    print("config %s  head %s  mode %s  init %s  envs %d  rows/update %d"
          % (a.config, H, a.mode, a.init or "random", a.envs, 2 * a.envs * p.horizon))
    worst_align = worst_gae = 0.0
    pair_bad = 0
    for u in range(a.updates):
        last_values = tr.collect_rollout()
        buf = tr.buffer
        act = buf.actions[H].reshape(buf.T, buf.R, -1)[..., 0]
        used = buf.used[H].reshape(buf.T, buf.R, -1)[..., 0].bool()
        want = sign * (act > 0).to(buf.reward.dtype)
        worst_align = max(worst_align, float((buf.reward - want).abs().max()))
        adv, _ = tr._gae_fn(buf.reward, buf.value, buf.done, last_values.float(),
                            p.gamma, p.gae_lambda)
        dn = buf.done.bool()
        if dn.any():
            worst_gae = max(worst_gae, float((adv[dn] - (buf.reward[dn] - buf.value[dn])).abs().max()))
        dd = dn.reshape(buf.T, -1, 2)
        pair_bad += int((dd[..., 0] != dd[..., 1]).sum())
        rate_all = float((act > 0).float().mean())
        rate_used = float((act[used] > 0).float().mean()) if used.any() else float("nan")
        m = tr.update(last_values)
        tr.update_idx += 1
        if u % 4 == 0 or u == a.updates - 1:
            print("u%3d  P(%s>0): all rows %.3f  used rows %.3f  (used %.2f of rows)  ent %.3f  kl %.4f  clip %.3f"
                  % (u, H, rate_all, rate_used, float(used.float().mean()),
                     float(m.get("entropy", 0.0)), float(m.get("approx_kl", 0.0)),
                     float(m.get("clipfrac", 0.0))), flush=True)
    print("alignment: max |stored reward - reward of stored action| = %.2e" % worst_align)
    print("boundaries: max |adv - (r - V)| at dones = %.2e ; seat pairs ending on different steps: %d"
          % (worst_gae, pair_bad))
    shutil.rmtree(run_dir, ignore_errors=True)
    print("PROBE DONE")


if __name__ == "__main__":
    main()

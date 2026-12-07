"""Self-play vectorized environment.

Row layout: 2*n_envs rows, seat-major — row 2i is env i seat 0, row 2i+1 is
env i seat 1. One policy forward serves every row (mirror self-play); the
trainer may overwrite pool rows' actions with a frozen opponent's.

Serial version encodes observations in-process (Python encoder — the known
stage-1 bottleneck, replaced by the Rust encoder later). SubprocVecEnv shards
envs across worker processes with the same API.

Reward modes (docs/RL_STACK.md):
  win:         0 every step; at terminal +1 / -1 (tie: 0 both). gamma=1.
  margin:      0 every step; at terminal tanh((my-opp)/2000).
  money_dense: per-step (money_t - money_{t-1}) / 1000; no terminal bonus.
"""

import multiprocessing as mp

import numpy as np

from ..engine import Engine
from . import spec


REWARD_MODES = ("win", "margin", "money_dense")


def _terminal_rewards(mode, m0, m1):
    if mode == "win":
        if m0 > m1:
            return 1.0, -1.0
        if m1 > m0:
            return -1.0, 1.0
        return 0.0, 0.0
    if mode == "margin":
        r0 = float(np.tanh((m0 - m1) / 2000.0))
        return r0, -r0
    return 0.0, 0.0


class SelfPlayVecEnv:
    def __init__(self, n_envs, reward_mode="margin_econ", engine_config=None, seed0=0):
        assert reward_mode in REWARD_MODES, reward_mode
        self.n_envs = n_envs
        self.rows = 2 * n_envs
        self.reward_mode = reward_mode
        self.engine_config = engine_config
        self._rng = np.random.default_rng(seed0)
        self.engines = [Engine(config=engine_config, seed=int(self._rng.integers(2**31)))
                        for _ in range(n_envs)]
        self._prev_money = np.zeros(self.rows, dtype=np.float64)

    # ------------------------------------------------------------------ obs

    def _encode_rows(self):
        obs = {k: np.zeros((self.rows,) + s, dtype=np.float32) for k, s in spec.OBS_SPEC.items()
               if k not in ("unit_active", "unit_tile")}
        obs["unit_active"] = np.zeros((self.rows, spec.MAX_UNITS), dtype=bool)
        obs["unit_tile"] = np.zeros((self.rows, spec.MAX_UNITS), dtype=np.int32)
        masks = {}
        for k, s in spec.MASK_SPEC.items():
            dtype = np.int32 if k == "sell_upper" else bool
            masks[k] = np.zeros((self.rows,) + s, dtype=dtype)
        for i, eng in enumerate(self.engines):
            for seat in range(2):
                r = 2 * i + seat
                o = spec.encode_obs(eng, seat)
                for k in obs:
                    obs[k][r] = o[k]
                m = spec.compute_masks(eng, seat)
                for k in masks:
                    masks[k][r] = m[k]
        return obs, masks

    def reset(self):
        for i, eng in enumerate(self.engines):
            eng.reset(seed=int(self._rng.integers(2**31)))
        for i, eng in enumerate(self.engines):
            self._prev_money[2 * i] = eng.farms[0]["money"]
            self._prev_money[2 * i + 1] = eng.farms[1]["money"]
        return self._encode_rows()

    # ----------------------------------------------------------------- step

    def step(self, actions):
        """actions: dict head -> np array [rows, ...] of head-native samples."""
        rewards = np.zeros(self.rows, dtype=np.float32)
        dones = np.zeros(self.rows, dtype=bool)
        episode_infos = []

        for i, eng in enumerate(self.engines):
            per_seat = []
            for seat in range(2):
                r = 2 * i + seat
                act = {k: actions[k][r] for k in actions}
                per_seat.append(spec.ground_actions(eng, seat, act))
            _, ep_rewards, done = eng.step(per_seat)

            m0 = eng.farms[0]["money"]
            m1 = eng.farms[1]["money"]
            if self.reward_mode == "money_dense":
                rewards[2 * i] = (m0 - self._prev_money[2 * i]) / 1000.0
                rewards[2 * i + 1] = (m1 - self._prev_money[2 * i + 1]) / 1000.0
            self._prev_money[2 * i] = m0
            self._prev_money[2 * i + 1] = m1

            if done:
                r0, r1 = _terminal_rewards(self.reward_mode, m0, m1)
                rewards[2 * i] += r0
                rewards[2 * i + 1] += r1
                dones[2 * i] = dones[2 * i + 1] = True
                episode_infos.append({
                    "env": i, "money": [m0, m1],
                    "margin": m0 - m1,
                    "winner": 0 if m0 > m1 else (1 if m1 > m0 else -1),
                })
                eng.reset(seed=int(self._rng.integers(2**31)))
                self._prev_money[2 * i] = eng.farms[0]["money"]
                self._prev_money[2 * i + 1] = eng.farms[1]["money"]

        obs, masks = self._encode_rows()
        return obs, masks, rewards, dones, episode_infos


# --------------------------------------------------------------------------
# Subprocess sharding
# --------------------------------------------------------------------------


def _worker(remote, parent_remote, n_envs, reward_mode, engine_config, seed0):
    parent_remote.close()
    env = SelfPlayVecEnv(n_envs, reward_mode, engine_config, seed0)
    while True:
        cmd, data = remote.recv()
        if cmd == "reset":
            remote.send(env.reset())
        elif cmd == "step":
            remote.send(env.step(data))
        elif cmd == "close":
            remote.close()
            break


class SubprocSelfPlayVecEnv:
    """Same API as SelfPlayVecEnv; envs sharded over worker processes."""

    def __init__(self, n_envs, n_workers, reward_mode="margin_econ",
                 engine_config=None, seed0=0):
        assert n_envs % n_workers == 0, "n_envs must divide evenly across workers"
        self.n_envs = n_envs
        self.rows = 2 * n_envs
        self.n_workers = n_workers
        self.per_worker = n_envs // n_workers
        ctx = mp.get_context("spawn")
        self.remotes, work_remotes = zip(*[ctx.Pipe() for _ in range(n_workers)])
        self.procs = []
        for w in range(n_workers):
            p = ctx.Process(
                target=_worker,
                args=(work_remotes[w], self.remotes[w], self.per_worker,
                      reward_mode, engine_config, seed0 + 10_000 * w),
                daemon=True,
            )
            p.start()
            self.procs.append(p)
            work_remotes[w].close()

    def _gather(self, results):
        obs = {k: np.concatenate([r[0][k] for r in results]) for k in results[0][0]}
        masks = {k: np.concatenate([r[1][k] for r in results]) for k in results[0][1]}
        if len(results[0]) == 2:
            return obs, masks
        rewards = np.concatenate([r[2] for r in results])
        dones = np.concatenate([r[3] for r in results])
        infos = []
        for w, r in enumerate(results):
            for info in r[4]:
                info = dict(info)
                info["env"] += w * self.per_worker
                infos.append(info)
        return obs, masks, rewards, dones, infos

    def reset(self):
        for remote in self.remotes:
            remote.send(("reset", None))
        return self._gather([remote.recv() for remote in self.remotes])

    def step(self, actions):
        rows_per_worker = 2 * self.per_worker
        for w, remote in enumerate(self.remotes):
            sl = slice(w * rows_per_worker, (w + 1) * rows_per_worker)
            remote.send(("step", {k: v[sl] for k, v in actions.items()}))
        return self._gather([remote.recv() for remote in self.remotes])

    def close(self):
        for remote in self.remotes:
            remote.send(("close", None))
        for p in self.procs:
            p.join(timeout=5)

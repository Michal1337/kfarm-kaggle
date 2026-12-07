"""PPO self-play trainer.

Structure follows OWL (kaggle-orbit-wars) train/ppo.py; see docs/RL_STACK.md
for the decision log. Throughput features:
  - torch-env backend: obs/masks/actions never leave the training device
  - teacher pre-pass: last-best head log-probs computed once per rollout
    (chunked, no-grad, bf16), not per minibatch (OWL _precompute_teacher_targets)
  - bf16 autocast update, TF32 matmuls, fused Adam, optional torch.compile
  - DDP: torchrun-launched multi-GPU; per-rank env shards, grad all-reduce,
    rank-0 eval/promotion/checkpointing (dgx/A100 flags)
"""

import json
import math
import os
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from . import spec
from .config import TrainConfig
from .net import model_cfg_record, teacher_kl
from .symswap import swap_joint_obs, swap_rows
from .torch_env import TorchVecEnv
from .vec_env import SelfPlayVecEnv, SubprocSelfPlayVecEnv

TEACHER_HEADS = ("unit_op", "unit_target", "unit_qty", "sell", "buy", "buy_seed",
                 "buy_animal", "hire", "land")


def compile_available(device):
    """True if torch.compile actually works here.

    torch.compile is lazy — it raises at first CALL, not at wrap time — so a
    try/except around the wrap is not enough. Probe with a trivial compiled
    function (no Triton on Windows dev boxes; some cluster stacks too).
    """
    try:
        f = torch.compile(lambda x: x * 2 + 1)
        f(torch.ones(4, device=device))
        return True
    except Exception as e:
        print(f"torch.compile unavailable ({type(e).__name__}), running eager")
        return False


def resolve_device(name, local_rank=None):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        if local_rank is None:
            return torch.device("cuda")
        # the launcher exposes ONE device per rank, so a rank owns cuda:0
        # whatever its LOCAL_RANK; with every device visible this is the
        # identity, so the old layout keeps working too
        return torch.device(f"cuda:{local_rank % max(1, torch.cuda.device_count())}")
    return torch.device("cpu")


def obs_to_torch(obs, device):
    if torch.is_tensor(next(iter(obs.values()))):
        return obs                                             # torch backend: already on device
    out = {}
    for k, v in obs.items():
        t = torch.from_numpy(np.ascontiguousarray(v))
        out[k] = t.to(device, dtype=torch.long) if k == "unit_tile" else t.to(device)
    return out


def masks_to_torch(masks, device):
    if torch.is_tensor(next(iter(masks.values()))):
        return masks
    out = {}
    for k, v in masks.items():
        t = torch.from_numpy(np.ascontiguousarray(v))
        out[k] = t.to(device, dtype=torch.long) if k == "sell_upper" else t.to(device)
    return out


def v1_obs_spec():
    out = {}
    for k, s in spec.OBS_SPEC.items():
        dt = (torch.bool if k == "unit_active"
              else torch.long if k == "unit_tile" else torch.float32)
        out[k] = (s, dt)
    return out



def load_state_filtered(net, state, tag="", verbose=True, strict=False):
    """Load a state dict, keeping only matching-shape tensors (arch changes:
    e.g. linear->softmax critic). New/mismatched params keep fresh init.

    strict=True forbids that fallback. Use it wherever a partially loaded net
    is worse than no net at all -- above all the EVAL REFERENCE and the
    OPPONENT POOL, which are supposed to be fixed strong players: silently
    re-initialising most of their tensors turns them into noise and the gate
    then reports a meaningless win rate. That is not hypothetical; it cost 10
    hours once on obs v3, and again on 2026-09-17 when a 152-dim arm loaded a
    128-dim reference and kept 15 tensors out of the whole net.
    """
    try:
        net.load_state_dict(state)
        return
    except RuntimeError:
        tsd = net.state_dict()
        keep = {k: v for k, v in state.items()
                if k in tsd and tsd[k].shape == v.shape}
        dropped = sorted((set(state) | set(tsd)) - set(keep))
        if strict:
            raise SystemExit(
                "%s: checkpoint does not match this architecture -- would keep "
                "%d tensors and re-initialise %d. A partially loaded reference "
                "is noise, not a yardstick. Point eval_ref_path/opponent_pool "
                "at a checkpoint of THIS architecture, or set it to null. "
                "  first mismatches: %s" % (tag, len(keep), len(dropped), dropped[:6]))
        net.load_state_dict(keep, strict=False)
        if verbose:
            print(f"partial arch load[{tag}]: kept {len(keep)}, "
                  f"fresh/dropped {dropped[:6]}...")


class RolloutBuffer:
    """[T, ...] tensors on the training device. R = 2 * n_envs rows.

    Observations are stored with batch dim `obs_batch` (= rows for the v1
    per-seat arch; = n_games for the joint arch, whose obs are game-shaped)
    while actions/masks/rewards are always row-shaped. Float observations may
    be stored in bf16 (obs_dtype): halves the largest allocation at ~1e-3
    feature precision, consumed natively by the bf16-autocast update.
    """

    def __init__(self, horizon, rows, device, obs_dtype=torch.float32,
                 obs_spec=None, obs_batch=None, action_spec=None,
                 mask_spec=None, mask_long_keys=("sell_upper",)):
        self.T, self.R, self.device = horizon, rows, device
        self.obs_batch = obs_batch if obs_batch is not None else rows
        obs_spec = obs_spec or v1_obs_spec()
        z = lambda *shape, dtype=torch.float32: torch.zeros(*shape, dtype=dtype, device=device)
        self.obs = {}
        for k, (shape, dt) in obs_spec.items():
            store = obs_dtype if dt is torch.float32 else dt
            self.obs[k] = z(horizon, self.obs_batch, *shape, dtype=store)
        self.masks = {}
        for k, s in (mask_spec or spec.MASK_SPEC).items():
            dt = torch.long if k in mask_long_keys else torch.bool
            self.masks[k] = z(horizon, rows, *s, dtype=dt)
        if action_spec is None:
            action_spec = {
                "unit_op": (spec.MAX_UNITS,), "unit_target": (spec.MAX_UNITS,),
                "unit_qty": (spec.MAX_UNITS,),
                "sell": (spec.N_PRODUCT_TOKENS,),
                "buy": (len(spec.BUYABLE),), "buy_seed": (len(spec.CROP_LIST),),
                "buy_animal": (len(spec.ANIMAL_LIST),),
                "hire": (1,), "land": (1,),
            }
        self.actions = {k: z(horizon, rows, *s, dtype=torch.long)
                        for k, s in action_spec.items()}
        self.used = {k: z(horizon, rows, *v.shape[2:], dtype=torch.bool)
                     for k, v in self.actions.items()}
        self.logp = z(horizon, rows)
        self.value = z(horizon, rows)
        self.reward = z(horizon, rows)
        self.done = z(horizon, rows, dtype=torch.bool)
        self.aux_target = z(horizon, rows)
        self.aux_valid = z(horizon, rows, dtype=torch.bool)

    def write_obs(self, t, obs, masks, out):
        """Snapshot pre-step obs/masks/actions. MUST be called before
        env.step(): with static env buffers the tensors are reused in place."""
        for k in self.obs:
            self.obs[k][t] = obs[k]
        for k in self.masks:
            self.masks[k][t] = masks[k]
        for k in self.actions:
            self.actions[k][t] = out.actions[k]
            self.used[k][t] = out.used[k]
        self.logp[t] = out.logp.detach().float()
        self.value[t] = out.value.detach().float()

    def write_rew(self, t, reward, done):
        self.reward[t] = torch.as_tensor(reward, device=self.device, dtype=torch.float32)
        self.done[t] = torch.as_tensor(done, device=self.device)

    def write(self, t, obs, masks, out, reward, done):
        self.write_obs(t, obs, masks, out)
        self.write_rew(t, reward, done)


def resolve_rank_sizing(cfg, world):
    """Turn the GLOBAL sizing keys into the PER-RANK ones the trainer uses.

    n_envs and minibatch_size are per rank, so one yaml is two different
    recipes on 2 and 4 ranks: four ranks collect twice the data per update AND
    average every gradient over twice the samples. That confound is exactly
    what separated the tile-1.0 arms D (4 ranks) and r2 (2 ranks). Setting
    n_envs_total and/or minibatch_global pins the quantities that actually
    matter and leaves the rank count as a pure throughput choice.

    Returns a dict of the resolved numbers, for logging.
    """
    if cfg.env.n_envs_total is not None:
        assert cfg.env.n_envs_total % world == 0, (
            f"n_envs_total {cfg.env.n_envs_total} not divisible by "
            f"world {world}")
        cfg.env.n_envs = cfg.env.n_envs_total // world
    if cfg.ppo.minibatch_global is not None:
        assert cfg.ppo.minibatch_global % world == 0, (
            f"minibatch_global {cfg.ppo.minibatch_global} not divisible by "
            f"world {world}")
        cfg.ppo.minibatch_size = cfg.ppo.minibatch_global // world
    rows = 2 * cfg.env.n_envs * cfg.ppo.horizon        # both seats per env-step
    return {"world": world,
            "envs_per_rank": cfg.env.n_envs,
            "envs_total": cfg.env.n_envs * world,
            "mb_per_rank": cfg.ppo.minibatch_size,
            "mb_global": cfg.ppo.minibatch_size * world,
            "rows_per_rank": rows,
            "rows_total": rows * world,
            "opt_steps_max": -(-rows // cfg.ppo.minibatch_size)}


def compute_gae(rewards, values, dones, last_values, gamma, lam):
    T = rewards.shape[0]
    advantages = torch.zeros_like(rewards)
    last_adv = torch.zeros_like(last_values)
    for t in range(T - 1, -1, -1):
        next_value = last_values if t == T - 1 else values[t + 1]
        nonterminal = 1.0 - dones[t].float()
        delta = rewards[t] + gamma * next_value * nonterminal - values[t]
        last_adv = delta + gamma * lam * nonterminal * last_adv
        advantages[t] = last_adv
    return advantages, advantages + values


class PPOTrainer:
    def __init__(self, cfg: TrainConfig):
        cfg.validate()
        self.cfg = cfg

        # ---- distributed context ----
        # torchrun sets RANK/LOCAL_RANK/WORLD_SIZE; srun-launched jobs get the
        # same info from SLURM_* (torchrun's launcher segfaults on Eden dgx
        # nodes, so `srun --ntasks=N` is the supported multi-GPU launch path).
        if "RANK" not in os.environ and "SLURM_PROCID" in os.environ \
                and int(os.environ.get("SLURM_NTASKS", 1)) > 1:
            os.environ["RANK"] = os.environ["SLURM_PROCID"]
            os.environ["WORLD_SIZE"] = os.environ["SLURM_NTASKS"]
            os.environ["LOCAL_RANK"] = os.environ.get("SLURM_LOCALID", "0")
            os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
            os.environ.setdefault("MASTER_PORT", "29517")
        self.rank = int(os.environ.get("RANK", 0))
        self.world = int(os.environ.get("WORLD_SIZE", 1))
        # DDP only when a rank was actually assigned: a stray WORLD_SIZE in the
        # shell (e.g. a job script exporting it before a sanity check) must not
        # trip env:// rendezvous
        self.ddp = self.world > 1 and "RANK" in os.environ

        # ---- rank-invariant sizing ----
        self._sizing = resolve_rank_sizing(cfg, self.world)
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        if self.ddp and not dist.is_initialized():
            dist.init_process_group("nccl" if torch.cuda.is_available() else "gloo")
        self.device = resolve_device(cfg.device, local_rank if self.ddp else None)
        if self.device.type == "cuda":
            if self.device.index is not None:
                torch.cuda.set_device(self.device)
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        self.run_dir = Path(cfg.out_dir) / cfg.run_name
        if self.rank == 0:
            self.run_dir.mkdir(parents=True, exist_ok=True)
            cfg.to_yaml(self.run_dir / "config.yaml")
            s = self._sizing
            print(f"sizing: world={s['world']} envs={s['envs_per_rank']}/rank "
                  f"({s['envs_total']} total) minibatch={s['mb_per_rank']}/rank "
                  f"({s['mb_global']} per optimizer step) "
                  f"rows={s['rows_total']} per update, "
                  f"<={s['opt_steps_max']} optimizer steps", flush=True)

        # ---- env (per-rank shard) ----
        # v2 (net2/spec2, the OWL-ladder rebuild) shares the joint arch's
        # game-shaped obs; every self.joint branch below applies to it.
        self.v2 = cfg.model.arch == "v2"
        self.joint = cfg.model.arch in ("joint", "v2")
        if self.joint:
            assert cfg.env.backend == "torch", "joint arch requires the torch env"
        rank_seed = cfg.env.seed0 + 77_777 * self.rank
        if cfg.env.backend == "torch":
            comp = (self.device.type == "cuda"
                    and cfg.env.n_envs <= cfg.env.compile_env_max_envs)
            self.env = TorchVecEnv(cfg.env.n_envs, device=self.device,
                                   reward_mode=cfg.env.reward_mode, seed=rank_seed,
                                   obs_mode=("v2" if self.v2 else
                                             "joint" if self.joint else "rows"),
                                   econ_melt_turns=cfg.env.econ_melt_turns,
                                   margin_econ_beta=cfg.env.margin_econ_beta,
                                   margin_econ_gap_coef=cfg.env.margin_econ_gap_coef,
                                   margin_econ_own_src=cfg.env.margin_econ_own_src,
                                   margin_econ_own_pot=cfg.env.margin_econ_own_pot or None,
                                   value_land=cfg.env.value_land,
                                   margin_econ_symlog=cfg.env.margin_econ_symlog,
                                   margin_econ_pot=cfg.env.margin_econ_pot,
                                   margin_econ_cap=cfg.env.margin_econ_cap,
                                   ref_state_bank=cfg.env.ref_state_bank or None,
                                   ref_state_frac=cfg.env.ref_state_frac,
                                   phi_liquid=cfg.env.phi_liquid,
                                   opp_sell_feat=getattr(cfg.env, 'opp_sell_feat', True),
                                   track_visible_cap=getattr(cfg.env, 'track_visible_cap', True),
                                   mask_shed_room=getattr(cfg.env, 'mask_shed_room', True),
                                   start_endowment_frac=cfg.env.start_endowment_frac,
                                   start_endowment_animals=cfg.env.start_endowment_animals,
                                   start_endowment_quads=cfg.env.start_endowment_quads,
                                   start_endowment_wheat=cfg.env.start_endowment_wheat,
                                   start_endowment_money=getattr(cfg.env, 'start_endowment_money', 0),
                                   phi_stream_beta=getattr(cfg.env, 'phi_stream_beta', 0.0),
                                   phi_tile_discount=getattr(cfg.env, 'phi_tile_discount', 1.0),
                                   phi_stream_tiers=getattr(cfg.env, 'phi_stream_tiers', False),
                                   phi_stream_max=getattr(cfg.env, 'phi_stream_max', False),
                                   phi_manure_beta=getattr(cfg.env, 'phi_manure_beta', 0.0),
                                   phi_crop_streams=getattr(cfg.env, 'phi_crop_streams', False),
                                   phi_crop_oneshot_max=getattr(cfg.env, 'phi_crop_oneshot_max', False),
                                   phi_crop_recur_max=getattr(cfg.env, 'phi_crop_recur_max', False),
                                   phi_first_cycle_fix=getattr(cfg.env, 'phi_first_cycle_fix', False),
                                   phi_goods_only=getattr(cfg.env, 'phi_goods_only', False),
                                   phi_animal_produce_only=getattr(cfg.env, 'phi_animal_produce_only', False),
                                   phi_crop_produce_only=getattr(cfg.env, 'phi_crop_produce_only', False),
                                   phi_terminal_zero=getattr(cfg.env, 'phi_terminal_zero', False),
                                   econ_melt_exp=getattr(cfg.env, 'econ_melt_exp', 1.0),
                                   margin_econ_sign_coef=cfg.env.margin_econ_sign_coef,
                                   market_mode=cfg.env.market_mode,
                                   compile_unit=cfg.env.compile_unit and comp,
                                   compile_obs=cfg.env.compile_obs and comp,
                                   # NOT gated by compile_env_max_envs: the step
                                   # compile is launch-bound, pays at any N
                                   compile_step=cfg.env.compile_step,
                                   env_graphs=cfg.env.env_graphs,
                                   stagger=cfg.env.stagger)
            if self.env.env_graphs:
                self.env.capture_step_graphs()
        elif cfg.env.n_workers:
            self.env = SubprocSelfPlayVecEnv(cfg.env.n_envs, cfg.env.n_workers,
                                             reward_mode=cfg.env.reward_mode,
                                             seed0=rank_seed)
        else:
            self.env = SelfPlayVecEnv(cfg.env.n_envs, reward_mode=cfg.env.reward_mode,
                                      seed0=rank_seed)
        self.rows = self.env.rows

        # ---- model / teacher ----
        torch.manual_seed(cfg.env.seed0)                        # same init on every rank
        # v2 only: the v1 and joint networks were removed (net.py header).
        from .net import KfarmNet2 as _NetCls
        self._net_cls = _NetCls
        if self.v2:
            from functools import partial
            from .net import HEAD_ORDER, teacher_kl2
            self._theads = HEAD_ORDER
            self._tkl = partial(
                teacher_kl2,
                sampled=getattr(cfg.model, "amount_stats", "exact") == "sampled",
                mix_k=getattr(cfg.model, "mixture_k", 8),
                smin=cfg.model.sell_log_scale_min,
                smax=cfg.model.sell_log_scale_max)
        else:
            self._theads, self._tkl = TEACHER_HEADS, teacher_kl
        self.model = _NetCls(cfg.model).to(self.device)
        if getattr(cfg.ppo, "explore_floor", None):
            self.model.explore_floor = {k: float(v) for k, v in cfg.ppo.explore_floor.items()}
            print("exploration floor:", self.model.explore_floor)
        self.compiled = cfg.ppo.compile and compile_available(self.device)
        if self.compiled:
            # the mix_grid2 compiler-disable splits _distributions into
            # fragments; Head.forward then compiles once per output width
            # (~10 distinct across the v2 heads) and the default cache of 8
            # silently drops the rest to eager. Static per-shape compiles
            # are fine — just allow enough of them.
            torch._dynamo.config.cache_size_limit = 64
        self._trunk_scope = (getattr(cfg.ppo, "compile_scope", "full") == "trunk"
                             and hasattr(self.model, "_streams"))
        if self.compiled and self._trunk_scope:
            # trunk-only compile (OWL model_compile="trunk"): the transformer
            # is standard, well-lowered ops and the FLOPs bulk; the exotic
            # v2 machinery (two-sided grids, mask gathers, sampling) stays
            # eager. Required on torch 2.11 — see config.compile_scope.
            self.model._streams = torch.compile(self.model._streams)
            self._compile_acts = False
        elif self.compiled:
            # compile the distribution computation (trunk + heads) only — the
            # sampling/gather layers stay eager (OWL: model_compile="trunk").
            # Collection additionally gets a CUDA-graphed variant
            # (reduce-overhead): static shapes per batch size, no per-kernel
            # launch overhead; grads never flow through it (act is no_grad).
            self.model._distributions = torch.compile(self.model._distributions)
            raw_act = self.model._infer_act
            self.model._infer_act = torch.compile(raw_act)
            self._compile_acts = True     # last_best compiled after its creation
            if cfg.ppo.collect_graphs and self.device.type == "cuda":
                self.model._dist_infer = torch.compile(raw_act, mode="reduce-overhead")
        # GAE's python loop is T launch-bound kernel batches; compiling fuses
        # them. Guarded to short horizons — unrolling 719 steps would compile
        # for minutes on the full-episode configs.
        self._gae_fn = torch.compile(compute_gae) \
            if (self.compiled and cfg.ppo.horizon <= 128) else compute_gae
        # streamed teacher pre-pass state (see _tp_step)
        self._tp_stream = None
        self._tp_cache = {}
        self._tp_ready = False
        if self.ddp:
            from torch.nn.parallel import DistributedDataParallel as DDP
            # every head is grad-touched via the zero-grad anchor in
            # _joint_logp_entropy, so unused-parameter tracking is off (perf)
            # the device this rank OWNS, not its rank number: the launcher
            # exposes one device per process, so that is cuda:0 everywhere
            self.ddp_model = DDP(self.model, device_ids=[self.device.index] if
                                 self.device.type == "cuda" else None,
                                 find_unused_parameters=False)
        else:
            self.ddp_model = None
        self.last_best = self._net_cls(cfg.model).to(self.device)
        self.last_best.load_state_dict(self._model_state())
        self.last_best.eval()
        for p in self.last_best.parameters():
            p.requires_grad_(False)
        if getattr(self, "_compile_acts", False):
            # champion's eval/teacher forward: plain compile (shape-safe)
            self.last_best._infer_act = torch.compile(self.last_best._infer_act)
        elif self.compiled and self._trunk_scope:
            self.last_best._streams = torch.compile(self.last_best._streams)

        # E-A kickstart: fixed teacher net (KL anchor + league opponent).
        # Default: teacher aliases last_best (classic behavior).
        self.teacher = self.last_best
        if cfg.ppo.teacher_fixed_path:
            tck = torch.load(cfg.ppo.teacher_fixed_path,
                             map_location=self.device, weights_only=True)
            tst = tck["model"] if isinstance(tck, dict) and "model" in tck else tck
            tst = {(k[len("_orig_mod."):] if k.startswith("_orig_mod.") else k): v
                   for k, v in tst.items()}
            from .net import align_opp_sell, model_cfg_of
            tst = align_opp_sell(tck, tst, self.env.opp_sell_feat, tag="teacher")
            tnet = self._net_cls(model_cfg_of(
                tck, tst, cfg.model, path=cfg.ppo.teacher_fixed_path,
                tag="teacher")).to(self.device)
            load_state_filtered(tnet, tst, tag="teacher")
            tnet.eval()
            for p in tnet.parameters():
                p.requires_grad_(False)
            if getattr(self, "_compile_acts", False):
                tnet._infer_act = torch.compile(tnet._infer_act)
            elif self.compiled and self._trunk_scope:
                tnet._streams = torch.compile(tnet._streams)
            self.teacher = tnet
            if self.rank == 0:
                print(f"fixed teacher loaded: {cfg.ppo.teacher_fixed_path}")

        # eval-gate yardstick: a frozen strong checkpoint instead of the
        # scripted starter (see PPOTrainConfig.eval_ref_path).
        self.eval_ref = None
        if cfg.ppo.eval_ref_path:
            rck = torch.load(cfg.ppo.eval_ref_path, map_location=self.device,
                             weights_only=True)
            rst = rck["model"] if isinstance(rck, dict) and "model" in rck else rck
            rst = {(k[len("_orig_mod."):] if k.startswith("_orig_mod.") else k): v
                   for k, v in rst.items()}
            from .net import align_opp_sell, assert_obs_v3, model_cfg_of
            rst = align_opp_sell(rck, rst, self.env.opp_sell_feat,
                                 tag="eval_ref")
            # the reference is a frozen OPPONENT, not a copy of this model:
            # build it at ITS OWN architecture so a differently-shaped arm can
            # still be measured against the same yardstick
            rmcfg = model_cfg_of(rck, rst, cfg.model, path=cfg.ppo.eval_ref_path,
                                 tag="eval_ref")
            if (rmcfg.embed_dim, rmcfg.depth, rmcfg.n_heads, rmcfg.mlp_ratio,
                    rmcfg.head_hidden) != (
                    cfg.model.embed_dim, cfg.model.depth, cfg.model.n_heads,
                    cfg.model.mlp_ratio, cfg.model.head_hidden):
                print(f"eval ref arch differs from this run: d={rmcfg.embed_dim} "
                      f"depth={rmcfg.depth} heads={rmcfg.n_heads} "
                      f"mlp={rmcfg.mlp_ratio} head_hidden={rmcfg.head_hidden}",
                      flush=True)
            rnet = self._net_cls(rmcfg).to(self.device)
            load_state_filtered(rnet, assert_obs_v3(rst, "eval_ref"),
                                tag="eval_ref", strict=True)
            rnet.eval()
            for p in rnet.parameters():
                p.requires_grad_(False)
            if getattr(self, "_compile_acts", False):
                rnet._infer_act = torch.compile(rnet._infer_act)
            elif self.compiled and self._trunk_scope:
                rnet._streams = torch.compile(rnet._streams)
            self.eval_ref = rnet
            if self.rank == 0:
                print(f"eval ref loaded: {cfg.ppo.eval_ref_path}")

        fused_ok = cfg.ppo.fused_adam and self.device.type == "cuda"
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=cfg.ppo.lr,
                                          betas=cfg.ppo.adam_betas, fused=fused_ok)
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, self._lr_lambda)

        obs_dtype = (torch.bfloat16 if cfg.ppo.bf16 and self.device.type == "cuda"
                     else torch.float32)
        if self.v2:
            from . import spec
            from .net import JOINT_OBS_SPEC
            self.buffer = RolloutBuffer(cfg.ppo.horizon, self.rows, self.device,
                                        obs_dtype=obs_dtype, obs_spec=JOINT_OBS_SPEC,
                                        obs_batch=self.rows // 2,
                                        action_spec=spec.ACTION_SPEC2,
                                        mask_spec=spec.MASK_SPEC2,
                                        mask_long_keys=spec.MASK_LONG_KEYS)
        elif self.joint:
            from .net import JOINT_OBS_SPEC
            self.buffer = RolloutBuffer(cfg.ppo.horizon, self.rows, self.device,
                                        obs_dtype=obs_dtype, obs_spec=JOINT_OBS_SPEC,
                                        obs_batch=self.rows // 2)
        else:
            self.buffer = RolloutBuffer(cfg.ppo.horizon, self.rows, self.device,
                                        obs_dtype=obs_dtype)
        self.update_idx = 0
        self.env_steps = 0
        self.promotions = 0
        self.episode_stats = deque(maxlen=200)
        self._obs, self._masks = None, None
        self._log_count = 0
        # opponent="starter": seat 1 of every env is the scripted bot; those
        # rows are executed in the env but excluded from every loss term.
        self.vs_scripted = cfg.env.opponent == "starter"
        w = torch.ones(self.rows, device=self.device)
        if self.vs_scripted:
            w[1::2] = 0.0
        # league mixing: seat-1 rows of the first K games are driven by the
        # (fixed) teacher during collect and excluded from every loss term.
        # Fixed designation keeps the mask static (buffer/loss weights stable).
        self.opp_rows = torch.zeros(self.rows, dtype=torch.bool, device=self.device)
        if cfg.ppo.opponent_mix_frac > 0:
            k_opp = int((self.rows // 2) * cfg.ppo.opponent_mix_frac)
            self.opp_rows[1:2 * k_opp:2] = True
            w = w.clone()
            w[self.opp_rows] = 0.0
        self.train_row_w = w
        # ---- opponent pool (the league) ----
        # Each member owns a STATIC slice of the opponent games; slicing the
        # game-shaped obs per member keeps total pool compute at ~one extra
        # forward over the opponent games instead of K full forwards.
        self.pool = []
        self.pool_stats = None
        if cfg.ppo.opponent_pool and cfg.ppo.opponent_mix_frac > 0:
            from .net import align_opp_sell, assert_obs_v3, model_cfg_of
            k_opp = int((self.rows // 2) * cfg.ppo.opponent_mix_frac)
            games = torch.arange(k_opp, device=self.device)
            K = len(cfg.ppo.opponent_pool)
            self._pool_env_member = torch.full((self.rows // 2,), -1,
                                               dtype=torch.long, device=self.device)
            for i, path in enumerate(cfg.ppo.opponent_pool):
                g = games[i::K]
                if path == "last_best":
                    net = None                    # resolved at collect time
                else:
                    ck = torch.load(path, map_location=self.device,
                                    weights_only=True)
                    st = ck["model"] if isinstance(ck, dict) and "model" in ck                         else ck
                    st = {(k[len("_orig_mod."):]
                           if k.startswith("_orig_mod.") else k): v
                          for k, v in st.items()}
                    net = self._net_cls(model_cfg_of(
                        ck, st, cfg.model, path=path, tag=f"pool:{path}")
                    ).to(self.device)
                    st = align_opp_sell(ck, st, self.env.opp_sell_feat,
                                        tag=f"pool:{path}")
                    load_state_filtered(net, assert_obs_v3(st, path),
                                        tag=f"pool:{path}", verbose=False,
                                        strict=True)
                    net.eval()
                    for prm in net.parameters():
                        prm.requires_grad_(False)
                rows_i = torch.cat([2 * g, 2 * g + 1])      # both rows of games
                self.pool.append({"name": path, "net": net, "games": g,
                                  "rows": rows_i.sort().values,
                                  "seat1": 2 * g + 1})
                self._pool_env_member[g] = i
            self.pool_stats = torch.zeros(K, 2, device=self.device)  # wins, games
            if self.rank == 0:
                print(f"opponent pool: {K} members x ~{k_opp // max(K,1)} games "
                      f"({', '.join(m['name'].split('/')[-1] for m in self.pool)})",
                      flush=True)
        # Model/teacher init above is seeded identically on every rank (DDP
        # needs equal weights). From here on the global torch RNG only drives
        # action SAMPLING (Gumbel-max / logistic draws in net.act) and
        # minibatch permutation, and those must NOT repeat across ranks or
        # the two ranks explore with one noise stream (found 2026-09-05).
        # The KL early-stop keys off n_mb, not the RNG, so cadence stays
        # rank-identical.
        torch.manual_seed(cfg.env.seed0 * 1_000_003 + 7919 * (self.rank + 1))
        self._log_file = (open(self.run_dir / "metrics.jsonl", "a", encoding="utf-8")
                          if self.rank == 0 else None)

    # ------------------------------------------------------------- utilities

    def _model_state(self):
        m = self.model._orig_mod if hasattr(self.model, "_orig_mod") else self.model
        return m.state_dict()

    def _autocast(self):
        return torch.autocast(device_type=self.device.type, dtype=torch.bfloat16,
                              enabled=self.cfg.ppo.bf16 and self.device.type == "cuda")

    def _lr_lambda(self, update):
        # pure-python floats only (numpy scalars poison weights_only checkpoints)
        p = self.cfg.ppo
        if update < p.warmup_updates:
            return float(update + 1) / p.warmup_updates
        if p.lr_schedule == "flat":
            return 1.0
        span = max(1, p.total_updates - p.warmup_updates)
        frac = min(1.0, float(update - p.warmup_updates) / span)
        cos = 0.5 * (1.0 + math.cos(math.pi * frac))
        return p.lr_min_ratio + (1.0 - p.lr_min_ratio) * cos

    # --------------------------------------------------------------- rollout

    def collect_rollout(self):
        cfg = self.cfg.ppo
        if self._obs is None:
            obs, masks = self.env.reset()
            self._obs = obs_to_torch(obs, self.device)
            self._masks = masks_to_torch(masks, self.device)

        ep_fills = []                                            # (t, margins [N] tensor)
        beh_pending = []                                         # rank-0 stat tensors
        tp = self._tp_active()
        self._tp_ready = False
        if tp and self._tp_stream is None:
            self._tp_stream = torch.cuda.Stream()
        self.model.eval()
        with torch.no_grad():
            for t in range(cfg.horizon):
                with self._autocast():                            # bf16-collect
                    out = self.model.act(self._obs, self._masks)
                # snapshot BEFORE stepping (env may reuse obs buffers in place)
                self.buffer.write_obs(t, self._obs, self._masks, out)
                if tp:
                    self._tp_step(t)     # teacher forward overlaps env.step
                if isinstance(self.env, TorchVecEnv):
                    exec_actions = out.actions
                    if self.vs_scripted:
                        from .scripted_torch import torch_starter
                        bot = torch_starter(self.env)
                        rm = self.train_row_w.bool()
                        # v2 dicts carry extra head-native keys the scripted
                        # bot lacks; the env only reads the primitive keys
                        exec_actions = {
                            k: torch.where(rm.view(-1, *([1] * (v.dim() - 1))),
                                           v, bot[k]) if k in bot else v
                            for k, v in out.actions.items()}
                    if self.pool:
                        # league seats, pool version: each member acts on ITS
                        # slice of the opponent games (obs is game-shaped, so
                        # slicing the leading dim selects whole games; the
                        # returned row actions are 2|g| long, seat 1 at 1::2).
                        # Clone before writing: exec_actions may alias
                        # out.actions, whose tensors the buffer stores.
                        exec_actions = {k: v.clone()
                                        for k, v in exec_actions.items()}
                        for m in self.pool:
                            net = m["net"] if m["net"] is not None                                 else self.last_best
                            g = m["games"]
                            sub_o = {k: v[g] for k, v in self._obs.items()}
                            sub_m = {k: v[m["rows"]] if v.shape[0] == self.rows
                                     else v[g]
                                     for k, v in self._masks.items()}
                            with self._autocast():
                                po = net.act(sub_o, sub_m)
                            for k, v in exec_actions.items():
                                if k in po.actions:
                                    v[m["seat1"]] = po.actions[k][1::2]
                    elif bool(self.opp_rows.any()):
                        # league seats: teacher plays seat 1 of designated games
                        with self._autocast():
                            opp = self.teacher.act(self._obs, self._masks)
                        om = self.opp_rows
                        exec_actions = {
                            k: torch.where(om.view(-1, *([1] * (v.dim() - 1))),
                                           opp.actions[k], v)
                            for k, v in exec_actions.items()}
                    obs, masks, rewards, dones, infos = self.env.step(exec_actions)
                    if infos is not None:
                        if "env_idx" in infos:      # staggered: subset finished
                            ep_fills.append((t, infos["margin"].clone(),
                                             infos["env_idx"]))
                        else:
                            ep_fills.append((t, infos["margin"].clone()))
                        if self.pool and "winner" in infos:
                            self._record_pool_results(infos)
                        if self.rank == 0:
                            # defer host reads to after the loop: float() here
                            # is ~100 GPU round-trips per terminal step
                            beh_pending.append({
                                "money": infos["money"][:32].clone(),
                                "margin": infos["margin"][:32].clone(),
                                **{k: infos[k].float().mean() for k in
                                   ("harvested", "sell_revenue", "sell_units", "plants",
                                    "animals", "quads", "hires")
                                   if k in infos}})
                else:
                    acts_np = {k: v.cpu().numpy() for k, v in out.actions.items()}
                    obs, masks, rewards, dones, infos = self.env.step(acts_np)
                    for info in infos:
                        m0, m1 = info["money"]
                        ep_fills.append((t, None, info["env"], m0 - m1))
                        self.episode_stats.append(info)
                self.buffer.write_rew(t, rewards, dones)
                self._obs = obs_to_torch(obs, self.device)
                self._masks = masks_to_torch(masks, self.device)
                self.env_steps += self.rows * self.world
            with self._autocast():
                last_values = self.model.compute_value(self._obs, self._masks)
        if tp:
            self._tp_join()

        # rank-0 behavior stats: one host-sync region instead of per-step
        for p in beh_pending:
            money, margin = p["money"].cpu(), p["margin"].cpu()
            beh = {k: float(p[k]) for k in
                   ("harvested", "sell_revenue", "sell_units", "plants", "animals",
                    "quads", "hires") if k in p}
            for e in range(money.shape[0]):
                self.episode_stats.append({
                    "money": [float(money[e, 0]), float(money[e, 1])],
                    "margin": float(margin[e]), **beh})

        # auxiliary margin targets (tensorized [T,R] scatter: the old per-row
        # loop was ~1600 host round-trips per staggered rollout)
        buf = self.buffer
        buf.aux_valid.zero_()
        if ep_fills and ep_fills[0][1] is not None:              # torch backend
            start = torch.zeros(self.rows, dtype=torch.long, device=self.device)
            tt = torch.arange(buf.T, device=self.device).unsqueeze(1)  # [T,1]
            for fill in ep_fills:
                if len(fill) == 2:                               # all envs end
                    t, margins = fill
                    tgt = torch.tanh(margins / 2000.0).float()   # [N]
                    per_row = torch.stack([tgt, -tgt], dim=1).reshape(self.rows)
                    row_mask = torch.ones(self.rows, dtype=torch.bool,
                                          device=self.device)
                else:                                            # staggered subset
                    t, margins, env_idx = fill
                    tgt = torch.tanh(margins / 2000.0).float()   # [K]
                    rows_idx = torch.stack([2 * env_idx, 2 * env_idx + 1],
                                           dim=1).reshape(-1)
                    per_row = torch.zeros(self.rows, device=self.device)
                    per_row[rows_idx] = torch.stack([tgt, -tgt], dim=1).reshape(-1)
                    row_mask = torch.zeros(self.rows, dtype=torch.bool,
                                           device=self.device)
                    row_mask[rows_idx] = True
                m = (tt >= start.unsqueeze(0)) & (tt <= t) & row_mask.unsqueeze(0)
                buf.aux_target.copy_(torch.where(m, per_row.unsqueeze(0),
                                                 buf.aux_target))
                buf.aux_valid |= m
                start = torch.where(row_mask, torch.full_like(start, t + 1), start)
        else:                                                    # python backend
            start_py = [0] * self.rows
            for fill in ep_fills:
                t, _, e, margin = fill
                tgt = float(np.tanh(margin / 2000.0))
                for r, sign in ((2 * e, 1.0), (2 * e + 1, -1.0)):
                    s = start_py[r]
                    buf.aux_target[s:t + 1, r] = sign * tgt
                    buf.aux_valid[s:t + 1, r] = True
                    start_py[r] = t + 1
        return last_values

    # ---------------------------------------------------- teacher pre-pass

    def _teacher_ready(self):
        """Fixed teacher: active from update 0. Last-best: after promotion #1."""
        return bool(self.cfg.ppo.teacher_fixed_path) or self.promotions > 0

    def _teacher_coef(self):
        p = self.cfg.ppo
        c = p.teacher_kl_coef
        if p.teacher_kl_anneal_updates > 0:
            f = min(1.0, self.update_idx / p.teacher_kl_anneal_updates)
            c = c + (p.teacher_kl_anneal_to - c) * f
        return c

    def _tp_active(self):
        cfg = self.cfg.ppo
        return (cfg.teacher_kl_coef > 0 and self._teacher_ready()
                and cfg.teacher_prepass_collect
                and self.device.type == "cuda")

    @torch.no_grad()
    def _tp_step(self, t):
        """Teacher forward for rollout step t on a side CUDA stream.

        Overlaps the frozen last-best's forwards with env stepping (compute
        that idles between env batches) instead of serially extending update.
        Inputs are the buffer's step-t snapshots — stable for the rest of the
        rollout — never the env's in-place obs. Event protocol: the side
        stream waits on an event recorded AFTER write_obs (snapshot complete);
        _tp_join makes the default stream wait on the side stream before
        update indexes the cache. Cache layout matches update's flatten:
        flat row = t*R + r, so the step-t slice is [t*R, (t+1)*R)."""
        buf, R = self.buffer, self.buffer.R
        ev = torch.cuda.Event()
        ev.record()
        with torch.cuda.stream(self._tp_stream):
            self._tp_stream.wait_event(ev)
            with self._autocast():
                _, _, _, _, tl = self.teacher.evaluate_actions(
                    {k: v[t] for k, v in buf.obs.items()},
                    {k: v[t] for k, v in buf.masks.items()},
                    {k: v[t] for k, v in buf.actions.items()},
                    {k: v[t] for k, v in buf.used.items()})
            for h in self._theads:
                v = tl[h].to(torch.bfloat16)
                c = self._tp_cache.get(h)
                if c is None:
                    c = self._tp_cache[h] = torch.empty(
                        buf.T * R, *v.shape[1:], device=self.device,
                        dtype=torch.bfloat16)
                c[t * R:(t + 1) * R] = v

    def _tp_join(self):
        """End-of-collect barrier: cache is complete before anyone reads it."""
        ev = torch.cuda.Event()
        ev.record(self._tp_stream)
        torch.cuda.current_stream().wait_event(ev)
        self._tp_ready = True

    @torch.no_grad()
    def _teacher_prepass(self, f_obs, f_masks, f_actions, f_used, n, chunk=4096):
        """Cache last-best per-head log-prob grids for the whole rollout once.

        Joint arch: obs are game-flat; game slice [s,e) maps to the contiguous
        row slice [2s,2e) (row = 2*game_flat + seat by construction).
        """
        cache = {}
        n_obs = n // 2 if self.joint else n
        for s in range(0, n_obs, chunk):
            e = min(n_obs, s + chunk)
            osl = slice(s, e)
            sl = slice(2 * s, 2 * e) if self.joint else osl
            mb_obs = {k: v[osl] for k, v in f_obs.items()}
            mb_masks = {k: v[sl] for k, v in f_masks.items()}
            mb_act = {k: v[sl] for k, v in f_actions.items()}
            mb_used = {k: v[sl] for k, v in f_used.items()}
            with self._autocast():
                _, _, _, _, t_logp = self.teacher.evaluate_actions(
                    mb_obs, mb_masks, mb_act, mb_used)
            for h in self._theads:
                # bf16 storage: the exact-n grids are large (buy_seed alone is
                # 5x1001/row) — fp32 caching would cost ~19 GB at N=4096.
                # bf16 logp noise is negligible for a KL regularizer.
                v = t_logp[h].to(torch.bfloat16)
                if h not in cache:
                    cache[h] = torch.empty(n, *v.shape[1:], device=self.device,
                                           dtype=torch.bfloat16)
                cache[h][sl] = v
        return cache

    # ---------------------------------------------------------------- update

    def update(self, last_values):
        cfg = self.cfg.ppo
        buf = self.buffer
        advantages, returns = self._gae_fn(
            buf.reward, buf.value, buf.done, last_values.float(), cfg.gamma, cfg.gae_lambda)
        if cfg.value_lambda is not None and cfg.value_lambda != cfg.gae_lambda:
            # two-lambda: value targets at lambda_v (=1.0 with full-episode
            # rollouts -> pure Monte-Carlo outcome labels at every depth, the
            # "stamping"), advantages keep the variance-reduced gae_lambda
            _, returns = self._gae_fn(
                buf.reward, buf.value, buf.done, last_values.float(),
                cfg.gamma, cfg.value_lambda)
        if cfg.normalize_advantages:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # OWL winner-CE: distributional GAE(lambda) target on p(win).
        #   q_t = (1-lam)*p(s_{t+1}) + lam*q_{t+1}   (non-terminal)
        #   q_t = terminal winner distribution        (done; from the +-1 reward)
        # Row-local form: q for row r is that seat's win-prob target, and the
        # two rows of a game stay consistent because p0+p1=1 by softmax and
        # terminal r1=-r0. Bootstrap at the rollout cut uses last_values.
        winner_q = None
        if cfg.value_loss == "winner_ce":
            with torch.no_grad():
                pv = (buf.value + 1.0) * 0.5                  # [T,R] p per row
                p_last = (last_values.float() + 1.0) * 0.5
                q = torch.zeros_like(pv)
                nxt = p_last
                lam = cfg.gae_lambda
                for t in range(buf.T - 1, -1, -1):
                    term = (buf.reward[t] + 1.0) * 0.5        # winner dist at done
                    cont = (1.0 - lam) * nxt + lam * (q[t + 1] if t + 1 < buf.T
                                                      else p_last)
                    q[t] = torch.where(buf.done[t], term, cont)
                    nxt = pv[t]
                winner_q = q

        T, R = buf.T, buf.R
        n = T * R
        flat = lambda x: x.reshape(n, *x.shape[2:])
        n_obs = T * buf.obs_batch
        f_obs = {k: v.reshape(n_obs, *v.shape[2:]) for k, v in buf.obs.items()}
        f_masks = {k: flat(v) for k, v in buf.masks.items()}
        f_actions = {k: flat(v) for k, v in buf.actions.items()}
        f_used = {k: flat(v) for k, v in buf.used.items()}
        f_logp, f_value = flat(buf.logp), flat(buf.value)
        f_adv, f_ret = flat(advantages), flat(returns)
        # Explained variance + return spread. Raw value_loss is uninformative:
        # it scales with the reward normalizer (the 200k cap shrinks targets
        # ~200x vs the /1000 era, so v prints 0.0000 regardless of critic
        # quality) AND it goes to zero when every episode ends the same way.
        # EV is scale-free: ~1 = critic explains the outcome, ~0 = it is just
        # predicting the mean. ret_std says whether any signal is left at all.
        with torch.no_grad():
            _rv = f_ret.float().var(unbiased=False)
            self._ev = float(1.0 - (f_ret.float() - f_value.float()).var(unbiased=False)
                             / _rv.clamp_min(1e-12))
            self._ret_std = float(_rv.sqrt())
        f_aux_t, f_aux_v = flat(buf.aux_target), flat(buf.aux_valid)
        f_wq = flat(winner_q) if winner_q is not None else None
        f_w = self.train_row_w.repeat(T)                # per-row loss weights

        teacher_active = cfg.teacher_kl_coef > 0 and self._teacher_ready()
        # prepass cache is O(buffer x logp-grids): fine at horizon 64, ~100GB
        # at horizon 719 -> full-episode configs set teacher_prepass=false and
        # evaluate the teacher per-minibatch (same compute, zero cache)
        if teacher_active and self._tp_ready:
            t_cache = self._tp_cache      # filled during collect (side stream)
        elif teacher_active and cfg.teacher_prepass:
            t_cache = self._teacher_prepass(f_obs, f_masks, f_actions, f_used, n)
        else:
            t_cache = None

        # accumulate on-GPU: .item() per minibatch is a host round-trip, and
        # a full 128-minibatch pass was paying ~1300 of them
        metrics = {k: torch.zeros((), device=self.device) for k in
                   ("loss", "policy_loss", "value_loss", "entropy", "aux_loss",
                    "teacher_kl", "approx_kl", "clipfrac")}
        n_mb = 0
        _fresh = True          # next chunk starts a new optimizer step
        stop = False
        self.model.train()
        net = self.ddp_model if self.ddp else self.model
        mb = min(cfg.minibatch_size, n)
        n_acc = max(1, int(getattr(cfg, "grad_accum", 1)))
        n_step = 0            # optimizer steps (== minibatches); n_mb counts chunks
        for epoch in range(cfg.ppo_epochs):
            if stop:
                break
            if self.joint:
                # sample GAMES (a forward covers both seats); rows 2g and 2g+1
                g_mb = max(1, mb // 2)
                perm_g = torch.randperm(n_obs, device=self.device)
                batches = [(perm_g[s:s + g_mb],) for s in range(0, n_obs, g_mb)]
            else:
                perm = torch.randperm(n, device=self.device)
                batches = [(perm[s:s + mb],) for s in range(0, n, mb)]
            # grad_accum > 1: walk each minibatch in chunks, one backward per
            # chunk into the same .grad buffers, one optimizer step per
            # minibatch. Only peak memory changes.
            if n_acc > 1:
                chunked = []
                for (b_idx,) in batches:
                    c = max(1, (b_idx.shape[0] + n_acc - 1) // n_acc)
                    parts = [b_idx[i:i + c] for i in range(0, b_idx.shape[0], c)]
                    for j, part in enumerate(parts):
                        chunked.append((part, j == len(parts) - 1, len(parts)))
                batches = chunked
            else:
                batches = [(b_idx, True, 1) for (b_idx,) in batches]
            for (b_idx, is_last, n_parts) in batches:
                if self.joint:
                    obs_idx = b_idx
                    idx = torch.stack([2 * b_idx, 2 * b_idx + 1], 1).reshape(-1)
                else:
                    obs_idx = idx = b_idx
                mb_obs = {k: v[obs_idx] for k, v in f_obs.items()}
                mb_masks = {k: v[idx] for k, v in f_masks.items()}
                mb_actions = {k: v[idx] for k, v in f_actions.items()}
                mb_used = {k: v[idx] for k, v in f_used.items()}
                mb_logp, mb_adv, mb_ret = f_logp[idx], f_adv[idx], f_ret[idx]
                mb_oldv = f_value[idx]
                mb_auxt, mb_auxv = f_aux_t[idx], f_aux_v[idx]
                mb_wq = f_wq[idx] if f_wq is not None else None
                mb_w = f_w[idx]
                mb_tl = ({h: t_cache[h][idx] for h in self._theads}
                         if (teacher_active and t_cache is not None) else None)
                if cfg.seat_swap_aug and self.joint:
                    # seat-swap AUGMENTATION: mirror the first half of every
                    # minibatch (the game perm randomizes membership, so this
                    # is a random 50% per sample with zero host syncs). Makes
                    # the training data exactly seat-exchangeable, so seat-
                    # conditioned role conventions are counter-trained by
                    # their own reflection every update (see symswap.py).
                    gh = obs_idx.shape[0] // 2
                    rh = 2 * gh
                    if gh > 0:
                        half = swap_joint_obs({k: v[:gh] for k, v in mb_obs.items()})
                        mb_obs = {k: torch.cat([half[k], v[gh:]], 0)
                                  for k, v in mb_obs.items()}
                        rsw = lambda x: torch.cat([swap_rows(x[:rh]), x[rh:]], 0)
                        mb_masks = {k: rsw(v) for k, v in mb_masks.items()}
                        mb_actions = {k: rsw(v) for k, v in mb_actions.items()}
                        mb_used = {k: rsw(v) for k, v in mb_used.items()}
                        mb_logp, mb_adv, mb_ret = rsw(mb_logp), rsw(mb_adv), rsw(mb_ret)
                        mb_oldv, mb_auxt, mb_auxv = rsw(mb_oldv), rsw(mb_auxt), rsw(mb_auxv)
                        if mb_wq is not None:
                            mb_wq = rsw(mb_wq)
                        mb_w = rsw(mb_w)
                        if mb_tl is not None:
                            mb_tl = {h: rsw(v) for h, v in mb_tl.items()}

                with self._autocast():
                    if self.ddp:
                        new_logp, entropy, new_value, new_margin, head_logp = net(
                            mb_obs, mb_masks, mb_actions, mb_used)
                    else:
                        new_logp, entropy, new_value, new_margin, head_logp = \
                            self.model.evaluate_actions(mb_obs, mb_masks, mb_actions, mb_used)
                new_logp = new_logp.float()
                entropy = entropy.float()
                new_value = new_value.float()
                new_margin = new_margin.float()

                w = mb_w
                wsum = w.sum().clamp(min=1.0)
                wmean = lambda x: (x * w).sum() / wsum

                logratio = new_logp - mb_logp
                ratio = logratio.exp()
                adv = mb_adv
                pg1 = -adv * ratio
                pg2 = -adv * torch.clamp(ratio, 1.0 - cfg.clip_coef, 1.0 + cfg.clip_coef)
                policy_loss = wmean(torch.max(pg1, pg2))

                ret = mb_ret
                if cfg.value_loss == "winner_ce":
                    # p(win) = (value+1)/2 exactly (softmax critic); binary CE
                    # toward the distributional lambda-target. No vf clipping.
                    p_hat = ((new_value + 1.0) * 0.5).clamp(1e-6, 1.0 - 1e-6)
                    value_loss = wmean(-(mb_wq * p_hat.log()
                                         + (1.0 - mb_wq) * (1.0 - p_hat).log()))
                elif cfg.vf_clip_coef:
                    old_v = mb_oldv
                    v_clipped = old_v + torch.clamp(new_value - old_v,
                                                    -cfg.vf_clip_coef, cfg.vf_clip_coef)
                    value_loss = 0.5 * wmean(torch.max((new_value - ret) ** 2,
                                                       (v_clipped - ret) ** 2))
                else:
                    value_loss = 0.5 * wmean((new_value - ret) ** 2)

                # sync-free masked mean: boolean indexing + .any() are host
                # syncs PER MINIBATCH — dormant while aux was empty 10/11
                # buffers, but stagger fills aux every buffer (measured:
                # update 0.9s -> 11s). Multiply-mask keeps the margin head
                # graph-attached in the empty case too (DDP-safe).
                aux_w = (mb_auxv & (w > 0)).float()
                aux_loss = (((new_margin - mb_auxt) ** 2) * aux_w).sum() \
                    / aux_w.sum().clamp(min=1.0)

                if teacher_active:
                    if t_cache is not None:
                        # stored bf16; upcast so the KL math runs fp32
                        t_logp = {h: mb_tl[h].float() for h in self._theads}
                    else:
                        with torch.no_grad(), self._autocast():
                            _, _, _, _, t_raw = self.teacher.evaluate_actions(
                                mb_obs, mb_masks, mb_actions, mb_used)
                        t_logp = {h: t_raw[h].float() for h in self._theads}
                    kl_teacher = wmean(self._tkl(
                        t_logp, {h: head_logp[h].float() for h in self._theads},
                        mb_used))
                else:
                    kl_teacher = torch.zeros((), device=self.device)

                entropy_mean = wmean(entropy)
                loss = (policy_loss
                        + cfg.vf_coef * value_loss
                        + cfg.aux_margin_coef * aux_loss
                        - cfg.ent_coef * entropy_mean
                        + self._teacher_coef() * kl_teacher)

                if n_parts > 1:
                    loss = loss / n_parts          # mean over the whole minibatch
                if _fresh:
                    self.optimizer.zero_grad(set_to_none=True)
                    _fresh = False
                # DDP all-reduces on every backward, chunks included. That is
                # correct (averaging is linear, so accumulating averaged
                # partials == averaging the accumulated gradient) and cheap:
                # a 128 MB all_reduce measured ~0.0 s on this node. no_sync
                # would have to wrap the FORWARD too, which sits 100 lines up.
                loss.backward()
                if is_last:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), cfg.max_grad_norm)
                    self.optimizer.step()
                    n_step += 1
                    _fresh = True

                with torch.no_grad():
                    approx_kl = wmean((ratio - 1.0) - logratio)
                    clipfrac = wmean(((ratio - 1.0).abs() > cfg.clip_coef).float())
                metrics["loss"] += loss.detach()
                metrics["policy_loss"] += policy_loss.detach()
                metrics["value_loss"] += value_loss.detach()
                metrics["entropy"] += entropy_mean.detach()
                metrics["aux_loss"] += aux_loss.detach()
                metrics["teacher_kl"] += kl_teacher.detach()
                metrics["approx_kl"] += approx_kl
                metrics["clipfrac"] += clipfrac
                n_mb += 1
                # kl stop probed every 8th minibatch: the check costs an
                # all-reduce + host sync, and a stop up to 7 mbs late is
                # harmless. Cadence keys off n_mb so it is identical on every
                # rank — a desynced break hangs NCCL (job 1749079).
                if cfg.target_kl is not None and is_last and n_step % 8 == 0:
                    kl_dec = approx_kl.detach().clone()
                    if self.ddp:
                        dist.all_reduce(kl_dec, op=dist.ReduceOp.AVG)
                    if kl_dec.item() > cfg.target_kl:
                        stop = True
                        break

        self.scheduler.step()
        self._tp_ready = False           # cache is stale once weights moved
        keys = sorted(metrics)
        vals = torch.stack([metrics[k] for k in keys]) / max(n_mb, 1)
        if self.ddp:
            dist.all_reduce(vals, op=dist.ReduceOp.AVG)
        out = dict(zip(keys, vals.tolist()))         # single host sync
        out["lr"] = self.optimizer.param_groups[0]["lr"]
        if self.pool_stats is not None:
            ps = self.pool_stats.clone()
            if self.ddp:
                dist.all_reduce(ps, op=dist.ReduceOp.SUM)
            ps = ps.tolist()
            for m, (wins, games) in zip(self.pool, ps):
                name = m["name"].split("/")[-1].replace(".pt", "")
                out[f"pool_wr_{name}"] = (wins / games) if games > 0 else float("nan")
                out[f"pool_n_{name}"] = games
            self.pool_stats.zero_()
        out["minibatches"] = n_step        # OPTIMIZER STEPS (chunks with grad_accum: n_mb)
        out["explained_var"] = getattr(self, "_ev", float("nan"))
        out["ret_std"] = getattr(self, "_ret_std", float("nan"))
        return out

    # ------------------------------------------------------------ evaluation

    def _eval_env(self, key, n_games, seed0):
        """Persistent PER-RANK eval env: seeds offset by rank (each rank plays
        a different slice of worlds), static+compile_step so the compile
        warmup is paid once per process, reused across every gate."""
        envs = getattr(self, "_eval_envs", None)
        if envs is None:
            envs = self._eval_envs = {}
        if key not in envs:
            envs[key] = TorchVecEnv(n_games, device=self.device, reward_mode="margin_econ",
                                    seed=seed0 + 7777 * self.rank,
                                    obs_mode=("v2" if self.v2 else
                                              "joint" if self.joint else "rows"),
                                    market_mode="static", compile_step=True,
                                    opp_sell_feat=self.env.opp_sell_feat,
                                    track_visible_cap=self.env.track_visible_cap,
                                    mask_shed_room=self.env.mask_shed_room)
        return envs[key]

    def _eval_seats(self, n_games):
        cur_seat = torch.tensor([i % 2 for i in range(n_games)], device=self.device)
        row_is_cur = torch.zeros(2 * n_games, dtype=torch.bool, device=self.device)
        row_is_cur[2 * torch.arange(n_games, device=self.device) + cur_seat] = True
        return cur_seat, row_is_cur

    def _all_reduce_stats(self, *vals):
        t = torch.tensor(vals, dtype=torch.float64, device=self.device)
        if self.ddp:
            dist.all_reduce(t)          # identical totals -> identical verdicts
        return t.tolist()

    def _record_pool_results(self, infos):
        """Per-member league record from terminal infos: seat 0 is the
        learner, seat 1 the pool member; a tie counts as half a win. Until
        2026-09-08 pool_stats was allocated and never written."""
        w = infos["winner"]
        eidx = infos.get("env_idx")
        if eidx is None:
            eidx = torch.arange(w.shape[0], device=w.device)
        mem = self._pool_env_member[eidx]
        on = mem >= 0
        if not bool(on.any()):
            return
        w = w[on].float()
        score = torch.where(w == 0, torch.ones_like(w),
                            torch.where(w < 0, torch.full_like(w, 0.5),
                                        torch.zeros_like(w)))
        self.pool_stats[:, 0].index_add_(0, mem[on], score)
        self.pool_stats[:, 1].index_add_(0, mem[on], torch.ones_like(score))

    @torch.no_grad()
    def evaluate_vs_last_best(self, n_games=None, seed0=999_000):
        """ALL ranks: each plays eval_games/world episodes (current vs
        last_best, seats alternating), stats all_reduced — every rank returns
        the same global win-rate, so the promotion verdict needs no broadcast."""
        total = n_games or self.cfg.ppo.eval_games
        # wide waves: the env is launch-bound, so games/s scales ~freely with
        # width up to the training width — never evaluate in narrow batches
        n_games = max(1, min(total // self.world, self.cfg.env.n_envs))
        self.model.eval()
        # NO reduce-overhead graphs at eval shape (recapture destabilized
        # NCCL, job 1749061) — but _infer_act is plain-compiled and safely
        # re-specializes per shape, so eval still runs compiled
        saved_infer = getattr(self.model, "_dist_infer", None)
        self.model._dist_infer = None
        env = self._eval_env("best", n_games, seed0)
        cur_seat, row_is_cur = self._eval_seats(n_games)
        obs, masks = env.reset()
        wins = ties = games = 0
        while games < n_games:
            # DETERMINISTIC gates: deploy plays argmax, so the gate must
            # score the same policy the ladder sees (2026-08-27).
            out_cur = self.model.act(obs, masks, deterministic=True)
            out_best = self.last_best.act(obs, masks, deterministic=True)
            actions = {k: torch.where(row_is_cur.view(-1, *([1] * (v.dim() - 1))),
                                      out_cur.actions[k], v)
                       for k, v in out_best.actions.items()}
            obs, masks, _, _, infos = env.step(actions)
            if infos is not None:
                w = infos["winner"]
                games += w.shape[0]
                ties += int((w == -1).sum())
                wins += int((w == cur_seat.cpu().to(w.device)).sum())
        self.model._dist_infer = saved_infer
        w, t, g = self._all_reduce_stats(wins, ties, games)
        return (w + 0.5 * t) / max(g, 1), int(w), int(t), int(g)

    @torch.no_grad()
    def evaluate_vs_starter(self, n_games=None, seed0=777_000):
        """Absolute yardstick, ALL ranks, all_reduced, DETERMINISTIC.

        Opponent is the frozen eval_ref checkpoint when configured, else
        the scripted starter (which saturated at wr 1.000 and whose money
        column measures extraction against a passive bot)."""
        from .scripted_torch import torch_starter
        total = n_games or self.cfg.ppo.eval_games
        n_games = max(1, min(total // self.world, self.cfg.env.n_envs))
        self.model.eval()
        saved_infer = getattr(self.model, "_dist_infer", None)
        self.model._dist_infer = None
        env = self._eval_env("starter", n_games, seed0)
        cur_seat, row_is_cur = self._eval_seats(n_games)
        obs, masks = env.reset()
        wins = ties = games = 0
        money_model = money_starter = 0.0
        while games < n_games:
            out_cur = self.model.act(obs, masks, deterministic=True)
            if self.eval_ref is not None:
                bot = self.eval_ref.act(obs, masks, deterministic=True).actions
            else:
                bot = torch_starter(env)
            actions = {k: torch.where(row_is_cur.view(-1, *([1] * (v.dim() - 1))),
                                      out_cur.actions[k], v)
                       for k, v in bot.items()}
            obs, masks, _, _, infos = env.step(actions)
            if infos is not None:
                w = infos["winner"]
                m = infos["money"]
                games += w.shape[0]
                ties += int((w == -1).sum())
                wins += int((w == cur_seat.to(w.device)).sum())
                sel = cur_seat.to(m.device)
                money_model += float(m.gather(1, sel.view(-1, 1)).sum())
                money_starter += float(m.gather(1, (1 - sel).view(-1, 1)).sum())
        self.model._dist_infer = saved_infer
        w, t, g, mm, ms = self._all_reduce_stats(
            wins, ties, games, money_model, money_starter)
        return (w + 0.5 * t) / max(g, 1), mm / max(g, 1), ms / max(g, 1)

    # ------------------------------------------------------------ train loop

    def train(self):
        cfg = self.cfg.ppo
        t0 = time.time()
        steps_at_start = self.env_steps
        while self.update_idx < cfg.total_updates:
            it_start = time.time()
            last_values = self.collect_rollout()
            t_collect = time.time() - it_start
            metrics = self.update(last_values)
            t_update = time.time() - it_start - t_collect
            self.update_idx += 1

            it_time = time.time() - it_start
            sps = self.rows * cfg.horizon * self.world / it_time
            avg_sps = (self.env_steps - steps_at_start) / max(time.time() - t0, 1e-9)
            log = {
                "update": self.update_idx,
                "env_steps": self.env_steps,
                "sps": round(sps),
                "avg_sps": round(avg_sps),
                "collect_s": round(t_collect, 1),
                "update_s": round(t_update, 1),
                "time": round(time.time() - t0, 1),
                # rewards are zero-sum per pair: report the positive side's
                # mean (gap credit flowing to whichever seat is gaining)
                "rew_pos": round(float(self.buffer.reward.clamp(min=0).mean()), 5),
                # signed net mean: the profit gauge — a symmetric collapse shows
                # here (strongly negative) while rew_pos stays flat
                "rew_net": round(float(self.buffer.reward.mean()), 5),
                **{k: round(v, 6) for k, v in metrics.items()},
            }
            recent = list(self.episode_stats)
            if recent:
                if self.vs_scripted:
                    # seat 0 = model, seat 1 = scripted opponent
                    log["ep_money_model"] = round(
                        float(np.mean([info["money"][0] for info in recent])), 1)
                    log["ep_money_opp"] = round(
                        float(np.mean([info["money"][1] for info in recent])), 1)
                moneys = [m for info in recent for m in info["money"]]
                log["ep_money_mean"] = round(float(np.mean(moneys)), 1)
                log["ep_money_max"] = round(float(np.max(moneys)), 1)
                for k, short in (("harvested", "ep_harvest"),
                                 ("sell_revenue", "ep_sell_rev"),
                                 # units SOLD vs units GROWN is the churn
                                 # detector: BUYABLE = {WHEAT, FERTILIZER}, so
                                 # sell_units >> harvested means the policy is
                                 # buying goods and reselling them to inflate
                                 # revenue rather than farming. This is how the
                                 # S10 exploit was caught (1,330 sold vs 180
                                 # grown) and it has been collected in infos
                                 # but never logged since.
                                 ("sell_units", "ep_sell_units"),
                                 ("plants", "ep_plants"),
                                 ("hires", "ep_hires"),
                                 ("animals", "ep_animals"),
                                 ("quads", "ep_quads")):
                    vals = [info[k] for info in recent if k in info]
                    if vals:
                        log[short] = round(float(np.mean(vals)), 2)
                # mean |margin|: under mirror self-play mean margin is 0 by
                # symmetry — dispersion is the only training-log signal that
                # games are getting DECIDED rather than mirrored (zero-sum
                # modes have no other in-loop progress proxy)
                margs = [abs(info["margin"]) for info in recent if "margin" in info]
                if margs:
                    log["ep_margin_abs"] = round(float(np.mean(margs)), 1)

            if self.update_idx % cfg.eval_every == 0:
                # ALL ranks play their slice; stats are all_reduced inside, so
                # every rank holds the same global rate -> identical verdicts
                t_ev = time.time()
                win_rate, wins, ties, games = self.evaluate_vs_last_best()
                t_best = time.time() - t_ev
                sw, mm, ms = self.evaluate_vs_starter()
                t_starter = time.time() - t_ev - t_best
                if self.rank == 0:
                    log["eval_win_rate_vs_last_best"] = round(win_rate, 4)
                    log["eval_games"] = games
                    log["eval_vs_starter"] = round(sw, 4)
                    log["eval_money_model"] = round(mm, 1)
                    log["eval_money_starter"] = round(ms, 1)
                    log["eval_best_s"] = round(t_best, 1)
                    log["eval_starter_s"] = round(t_starter, 1)
                    log["eval_games_per_s"] = round(2 * games / max(t_best + t_starter, 1e-9), 1)
                if win_rate >= cfg.promote_threshold:
                    self.last_best.load_state_dict(self._model_state())
                    self.promotions += 1
                    log["promoted"] = self.promotions
                    if self.rank == 0:
                        self.save_checkpoint("checkpoint_last_best.pt")

            if self.rank == 0:
                self._log(log)
                if self.update_idx % cfg.checkpoint_every == 0:
                    self.save_checkpoint("checkpoint_latest.pt")
                # numbered snapshots for warm restarts: rolling back to
                # before a collapse needs history, not one overwritten file
                if cfg.snapshot_every and self.update_idx % cfg.snapshot_every == 0:
                    self.save_checkpoint(f"checkpoint_{self.update_idx:06d}.pt")
        if self.rank == 0:
            self.save_checkpoint("checkpoint_final.pt")
        if self.ddp:
            dist.barrier()

    # ------------------------------------------------------------------- io

    def _log(self, d):
        """JSONL (full record) + one self-describing key=value line per update."""
        if self._log_file is None:
            return
        self._log_file.write(json.dumps(d) + "\n")
        self._log_file.flush()

        total = self.cfg.ppo.total_updates
        parts = [
            f"step={d['env_steps']}",
            f"it={d['update']}/{total}",
            f"sps={d.get('sps', 0)}",
            f"avg={d.get('avg_sps', 0)}",
            f"pg={d.get('policy_loss', 0):.4f}",
            f"v={d.get('value_loss', 0):.4f}",
            # scale-free critic quality (v alone tracks the reward normalizer)
            f"ev={d.get('explained_var', float('nan')):.2f}",
            f"rstd={d.get('ret_std', float('nan')):.4f}",
            f"ent={d.get('entropy', 0):.3f}",
            f"clip={d.get('clipfrac', 0):.3f}",
            f"kl={d.get('approx_kl', 0):.4f}",
            f"tkl={d.get('teacher_kl', 0):.4f}",
        ]
        if "ep_money_model" in d:
            parts.append(f"money={d['ep_money_model']:.0f}/opp={d['ep_money_opp']:.0f}")
        elif "ep_money_mean" in d:
            parts.append(f"money={d['ep_money_mean']:.0f}")
        if "rew_pos" in d:
            parts.append(f"r+={d['rew_pos']:.4f}")
        for key, name in (("ep_money_max", "mmax"), ("ep_margin_abs", "|marg|"),
                          ("ep_harvest", "harv"), ("ep_sell_rev", "srev"),
                          ("ep_plants", "plants"),
                          ("ep_animals", "anim"), ("ep_quads", "quads"),
                          ("ep_hires", "hands")):
            if key in d:
                parts.append(f"{name}={d[key]:.0f}")
        parts.append(f"collect={d.get('collect_s', 0):.1f}s")
        parts.append(f"update={d.get('update_s', 0):.1f}s")
        print(" ".join(parts), flush=True)

        if "eval_win_rate_vs_last_best" in d:
            n = d.get("eval_games", self.cfg.ppo.eval_games)
            ev = [f"eval: best_wr={d['eval_win_rate_vs_last_best']:.3f}[n={n}]"]
            if "eval_vs_starter" in d:
                opp = "ref" if self.cfg.ppo.eval_ref_path else "starter"
                ev.append(f"{opp}_wr={d['eval_vs_starter']:.3f}[n={n}]")
                ev.append(f"money={d.get('eval_money_model', 0):.0f}"
                          f"/{opp}={d.get('eval_money_starter', 0):.0f}")
            if "eval_best_s" in d:
                ev.append(f"t={d['eval_best_s']:.0f}s+{d['eval_starter_s']:.0f}s"
                          f" ({d.get('eval_games_per_s', 0):.0f} games/s)")
            if "promoted" in d:
                ev.append(f"PROMOTED=#{d['promoted']}")
            print("  ".join(ev), flush=True)

    def save_checkpoint(self, name):
        """Atomic full-restart checkpoint: weights, teacher, optimizer
        moments, scheduler, counters, RNG. Env state is deliberately NOT
        saved — mid-flight episodes restart fresh on resume (costs one
        warmup rollout, nothing else). Flat LR keeps every checkpoint
        restart-compatible (no anneal position to disagree about)."""
        state = {
            "model": self._model_state(),
            "last_best": self.last_best.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "update_idx": self.update_idx,
            "env_steps": self.env_steps,
            "promotions": self.promotions,
            "rng_torch": torch.get_rng_state(),
            # what this model actually TRAINED on, so any later loader can
            # decide for itself whether the channel-8 column is meaningful
            "opp_sell": bool(self.env.opp_sell_feat),
            "model_cfg": model_cfg_record(self.cfg.model),
        }
        if torch.cuda.is_available():
            state["rng_cuda"] = torch.cuda.get_rng_state_all()
        tmp = self.run_dir / (name + ".tmp")
        torch.save(state, tmp)
        os.replace(tmp, self.run_dir / name)   # atomic: no torn checkpoints

    def load_checkpoint(self, path):
        ck = torch.load(path, map_location=self.device, weights_only=True)
        target = self.model._orig_mod if hasattr(self.model, "_orig_mod") else self.model
        from .net import align_opp_sell
        ck["model"] = align_opp_sell(ck, ck["model"], self.env.opp_sell_feat,
                                     tag="model")
        load_state_filtered(target, ck["model"], tag="model",
                            verbose=self.rank == 0)
        # partial checkpoints (e.g. BC/distilled inits carry only "model"):
        # clone doubles as its own first anchor; optimizer/scheduler/counters
        # keep their fresh-init values.
        load_state_filtered(self.last_best, ck.get("last_best", ck["model"]),
                            tag="last_best", verbose=self.rank == 0)
        if "optimizer" in ck:
            self.optimizer.load_state_dict(ck["optimizer"])
        if "scheduler" in ck:
            self.scheduler.load_state_dict(ck["scheduler"])
        # the config's lr WINS on resume. The optimizer state carries the lr
        # it was saved with (and the scheduler its base), so a changed yaml
        # was silently ignored until 2026-09-21; the alternative, a
        # weights-only restart, throws away Adam's moments for nothing.
        # (Lost in a later overwrite of this file; restored 2026-09-28.)
        if "optimizer" in ck:
            want = float(self.cfg.ppo.lr)
            have = float(self.optimizer.param_groups[0].get("initial_lr",
                                                            self.optimizer.param_groups[0]["lr"]))
            if abs(have - want) > 1e-12:
                for g in self.optimizer.param_groups:
                    g["lr"] = want * self._lr_lambda(self.scheduler.last_epoch)
                    g["initial_lr"] = want
                self.scheduler.base_lrs = [want] * len(self.optimizer.param_groups)
                if self.rank == 0:
                    print(f"lr overridden on resume: checkpoint had {have:g}, "
                          f"config says {want:g}", flush=True)
        self.update_idx = ck.get("update_idx", self.update_idx)
        self.env_steps = ck.get("env_steps", self.env_steps)
        self.promotions = ck.get("promotions", self.promotions)
        if "rng_torch" in ck:
            torch.set_rng_state(ck["rng_torch"].cpu().to(torch.uint8))
        if "rng_cuda" in ck and torch.cuda.is_available():
            try:
                torch.cuda.set_rng_state_all(
                    [s.cpu().to(torch.uint8) for s in ck["rng_cuda"]])
            except (RuntimeError, IndexError):
                pass   # different GPU count than at save time — fine

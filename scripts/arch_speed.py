"""Why is the flat arm slower? Time the architectures on ONE GPU.

bc5_main ran on h200_4g slices and bc5_flat on h200_3g slices, so 25% of the
observed gap is the allocation, not the model. This isolates the rest: same
device, same batch, same env, only the architecture changes.

The suspect is head_dim. Every arm uses n_heads=8, so d=152 gives head_dim=19
-- odd, and a miss for every tensor-core tile and every fused attention
kernel, which want 8/16/32/64. d=128 gives 16. If that is the cause, an
aligned width of the same size (160, head_dim 20; or 152 with 19 heads of 8)
recovers most of it.

Reports per-iteration forward and forward+backward time at the production
per-rank batch, plus parameter count, so speed and capacity are read together.
"""
import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kfarm.rl.config import TrainConfig
from kfarm.rl.net import KfarmNet2, ModelConfig
from kfarm.rl.torch_env import TorchVecEnv


def build_env(cfg, n, device):
    return TorchVecEnv(n, device=device, obs_mode="v2",
                       reward_mode=cfg.env.reward_mode,
                       market_mode=cfg.env.market_mode,
                       compile_unit=False, compile_obs=False,
                       compile_step=False, stagger=False)


def timeit(fn, iters, warmup=5):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/bc5_main.yaml")
    ap.add_argument("--envs", type=int, default=4096)      # per rank at 16384 total
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--arms", default="",
                    help="comma-separated d:heads:mlp:head_hidden[:depth], e.g. "
                         "320:8:2.0:0:6 -- overrides the built-in list")
    a = ap.parse_args()

    cfg = TrainConfig.from_yaml(a.config)
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    # production runs the update under bf16 autocast (ppo._autocast), and
    # tensor-core alignment only matters inside it, so measure there
    def ac():
        return torch.autocast("cuda", dtype=torch.bfloat16)

    env = build_env(cfg, a.envs, device)
    obs, masks = env.reset()

    def mk(d, mlp, hh, heads=8, depth=None):
        return ModelConfig(arch="v2", board_grid=cfg.model.board_grid,
                           embed_dim=d, depth=depth or cfg.model.depth,
                           n_heads=heads,
                           mlp_ratio=mlp, mixture_k=cfg.model.mixture_k,
                           amount_stats=cfg.model.amount_stats,
                           aux_margin=cfg.model.aux_margin, head_hidden=hh)

    if a.arms:
        arms = []
        for one in a.arms.split(","):
            parts = one.split(":")                 # d:heads:mlp:hh[:depth]
            d_, h_, mlp_, hh_ = parts[:4]
            L_ = int(parts[4]) if len(parts) > 4 else None
            arms.append(("d%-4s h%-3s L%-3s mlp%-4s %-6s"
                         % (d_, h_, L_ or cfg.model.depth, mlp_,
                            "hidden" if hh_ == "1" else "flat"),
                         mk(int(d_), float(mlp_), hh_ == "1", int(h_), L_)))
    else:
      arms = [
          ("bc5_main   d128 mlp4.0 hidden", mk(128, 4.0, True)),
          ("bc5_flat   d152 mlp2.0 flat  ", mk(152, 2.0, False)),
          ("aligned    d160 mlp2.0 flat  ", mk(160, 2.0, False)),
          ("aligned    d128 mlp2.0 flat  ", mk(128, 2.0, False)),
          ("19 heads   d152 mlp2.0 flat  ", mk(152, 2.0, False, heads=19)),
      ]
    print("%-34s %9s %10s %10s %10s" %
          ("arch", "params", "head_dim", "fwd ms", "fwd+bwd ms"))
    for name, mc in arms:
        if mc.embed_dim % mc.n_heads:
            print("%-30s  skipped: %d not divisible by %d heads"
                  % (name, mc.embed_dim, mc.n_heads))
            continue
        net = KfarmNet2(mc).to(device)
        n_par = sum(p.numel() for p in net.parameters())

        # the per-head `used` mask comes out of the rollout, exactly as the
        # trainer feeds it back into evaluate_actions
        with torch.no_grad():
            ref = net.act(obs, masks)
        acts, used = ref.actions, ref.used

        def fwd():
            with torch.no_grad(), ac():
                net.act(obs, masks)

        def fwdbwd():
            with ac():
                lp, ent, v, m, _ = net.evaluate_actions(obs, masks, acts, used)
            loss = -lp.float().mean() + v.float().pow(2).mean()
            net.zero_grad(set_to_none=True)
            loss.backward()

        f = timeit(fwd, a.iters)
        fb = timeit(fwdbwd, max(4, a.iters // 2))
        print("%-34s %9d %10d %10.2f %10.2f"
              % (name, n_par, mc.embed_dim // mc.n_heads, 1e3 * f, 1e3 * fb))
        del net
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

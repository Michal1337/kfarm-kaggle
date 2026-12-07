"""expV2b NaN bisect: same recipe, 4 variants x 4 updates on one GPU.
Isolates {compile, bf16} x v2 as the NaN source (CPU fp32 is clean)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from kfarm.rl.config import TrainConfig, EnvConfig, PPOTrainConfig
from kfarm.rl.net import ModelConfig
from kfarm.rl.ppo import PPOTrainer

def run(tag, compile_, bf16, scope="full"):
    cfg = TrainConfig(
        run_name=f"diag_{tag}", out_dir="runs/diag_v2b", device="cuda",
        env=EnvConfig(backend="torch", n_envs=2048, reward_mode="margin_econ",
                      stagger=True, econ_melt_turns=720, margin_econ_symlog=True,
                      margin_econ_pot="sqrt", phi_liquid=True, value_land=True,
                      seed0=127),
        model=ModelConfig(arch="v2", board_grid=5, embed_dim=128, depth=4,
                          n_heads=8, mixture_k=4),
        ppo=PPOTrainConfig(total_updates=4, horizon=32, minibatch_size=4096,
                           ppo_epochs=1, compile=compile_, bf16=bf16,
                           fused_adam=True, collect_graphs=False,
                           normalize_advantages=False, seat_swap_aug=True,
                           teacher_kl_coef=1e-3, eval_every=1000,
                           snapshot_every=0, compile_scope=scope),
    )
    tr = PPOTrainer(cfg)
    for i in range(4):
        lv = tr.collect_rollout()
        st = tr.update(lv)
        bad = [k for k, v in st.items() if hasattr(v, "__float__")
               and float(v) != float(v)]
        print(f"[{tag}] update {i} NaN: {bad or 'none'} "
              f"ent={float(st.get('entropy', float('nan'))):.3f} "
              f"kl={float(st.get('approx_kl', float('nan'))):.5f}", flush=True)
    del tr
    torch.cuda.empty_cache()

if __name__ == "__main__":
    print("torch", torch.__version__, torch.cuda.get_device_name(0), flush=True)
    run("trunkb1", True, True, scope="trunk")   # THE FIX: trunk-compile + bf16
    run("trunkb1x", True, True, scope="trunk")  # repeat: compile-cache stability
    print("DIAG DONE", flush=True)

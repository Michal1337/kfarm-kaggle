import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from kfarm.rl.net import ModelConfig
from kfarm.rl.net import KfarmNet2
from kfarm.rl.torch_env import TorchVecEnv

for ckpt, label, ref in [
    ("runs/expV2ref/checkpoint_latest.pt", "dense/ref", 0.7),
    ("runs/expV2winr/checkpoint_latest.pt", "+-1/ref", 0.7),
    ("runs/expV2tr/checkpoint_latest.pt", "logratio/ref", 0.7),
    ("runs/expV2bent/checkpoint_latest.pt", "dense/bare+ent", 0.0),
]:
    ck = torch.load(ckpt, map_location='cpu', weights_only=True)
    st = ck['model'] if 'model' in ck else ck
    st = {(k[10:] if k.startswith('_orig_mod.') else k): v for k, v in st.items()}
    net = KfarmNet2(ModelConfig(arch='v2', board_grid=5, embed_dim=128, depth=4,
                                n_heads=8, mixture_k=4, amount_stats='sampled')).cuda()
    net.load_state_dict(st); net.eval()
    torch.manual_seed(0)
    kw = dict(ref_state_bank='bc/states/ref_states_v1.pt', ref_state_frac=ref) if ref else {}
    env = TorchVecEnv(128, device='cuda', reward_mode='econ', seed=17, obs_mode='v2',
                      compile_unit=False, compile_obs=False, compile_step=False, **kw)
    obs, masks = env.reset()
    hire_commits = 0
    midday = []
    with torch.no_grad():
        for day in range(6):
            for t in range(24):
                out = net.act(obs, masks)
                hire_commits += int((out.actions['hire'] > 0).sum())
                obs, masks, *_ = env.step(out.actions)
                if t == 12:
                    midday.append(round(float(env.n_hands.float().mean()), 2))
    print('%-15s u%s midday hands d1-6: %s  hire_commits/seat-ep=%.2f' % (
        label, ck.get('update_idx','?'), midday, hire_commits/(256*0.2)), flush=True)
print('PROBE DONE', flush=True)

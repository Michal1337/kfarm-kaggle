import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from kfarm.rl.net import ModelConfig
from kfarm.rl.net import KfarmNet2
from kfarm.rl.torch_env import TorchVecEnv
from kfarm.rl import spec

for ckpt, label in [("runs/expV2ref/checkpoint_latest.pt", "dense/ref"),
                    ("runs/expV2refent/checkpoint_latest.pt", "dense/ref+ent")]:
    ck = torch.load(ckpt, map_location='cpu', weights_only=True)
    st = ck['model'] if 'model' in ck else ck
    st = {(k[10:] if k.startswith('_orig_mod.') else k): v for k, v in st.items()}
    net = KfarmNet2(ModelConfig(arch='v2', board_grid=5, embed_dim=128, depth=4,
                                n_heads=8, mixture_k=4, amount_stats='sampled')).cuda()
    net.load_state_dict(st); net.eval()
    torch.manual_seed(0)
    env = TorchVecEnv(128, device='cuda', reward_mode='econ', seed=23, obs_mode='v2',
                      ref_state_bank='bc/states/ref_states_v1.pt', ref_state_frac=1.0,
                      compile_unit=False, compile_obs=False, compile_step=False)
    obs, masks = env.reset()
    def mix(tag):
        c = [float((env.animal == i+1).sum(-1).float().mean()) for i in range(3)]
        print('  %s: %s' % (tag, {spec.ANIMAL_LIST[i]: round(c[i],2) for i in range(3)}), flush=True)
    print('== %s (u%s)' % (label, ck.get('update_idx','?')), flush=True)
    mix('day 0 (inherited)')
    with torch.no_grad():
        for t in range(718):
            out = net.act(obs, masks)
            obs, masks, *_ = env.step(out.actions)
            if t in (119, 359): mix('day %d' % ((t+1)//24))
    mix('bell (kept)')
print('DONE', flush=True)

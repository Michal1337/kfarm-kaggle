"""Bare-start behavioral audit for v2 checkpoints: does the policy BUY
animals from scratch, or only manage inherited ones?"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from kfarm.rl import spec
from kfarm.rl.net import ModelConfig
from kfarm.rl.net import KfarmNet2
from kfarm.rl.torch_env import TorchVecEnv, WHEAT

ckpt, label = sys.argv[1], sys.argv[2]
ck = torch.load(ckpt, map_location='cpu', weights_only=True)
st = ck['model'] if 'model' in ck else ck
st = {(k[10:] if k.startswith('_orig_mod.') else k): v for k, v in st.items()}
net = KfarmNet2(ModelConfig(arch='v2', board_grid=5, embed_dim=128, depth=4,
                            n_heads=8, mixture_k=4, amount_stats='sampled')).cuda()
net.load_state_dict(st); net.eval()
print(f'=== V2 AUDIT [{label}] update {ck.get("update_idx","?")} BARE x256 ===', flush=True)
torch.manual_seed(0)
env = TorchVecEnv(256, device='cuda', reward_mode='econ', seed=13, obs_mode='v2',
                  compile_unit=False, compile_obs=False, compile_step=False)
obs, masks = env._observe()
s = dict(abuy=0, aamt=0, wbuy=0, feed=0, care=0, build=0)
with torch.no_grad():
    for t in range(718):
        out = net.act(obs, masks)
        a = out.actions
        ag = a['animal_gate'] > 0
        s['abuy'] += int(ag.sum()); s['aamt'] += int((ag*a['animal_amount']).sum())
        s['wbuy'] += int((a['buy_gate'][:,0]>0).sum())
        on = a['unit_gate']>0; v = a['unit_verb']
        s['feed'] += int((on&(v==spec.V_FEED)).sum())
        s['care'] += int((on&(v==spec.V_CARE)).sum())
        s['build'] += int((on&((v==spec.V_BUILD_COOP)|(v==spec.V_BUILD_PASTURE))).sum())
        obs, masks, *_ = env.step(out.actions)
        if t % 168 == 167:
            print('day %2d: placed=%.2f shed_anim=%.2f quads=%.2f hands=%.1f money=%.0f' % (
                (t+1)//24, (env.animal>0).sum(-1).float().mean(),
                env.shed[:,:,9:].sum(-1).float().mean(),
                env.quads.float().mean(), env.n_hands.float().mean(),
                env.money.mean()), flush=True)
n = 512.0
print('final: money=%.0f placed_animals=%.2f quads=%.2f' % (
    env.money.mean(), (env.animal>0).sum(-1).float().mean(), env.quads.float().mean()))
print('per seat-episode: animal_buy_commits=%.2f (units %.2f) wheat_buys=%.2f FEED=%.1f CARE=%.1f BUILD=%.2f' % (
    s['abuy']/n, s['aamt']/n, s['wbuy']/n, s['feed']/n, s['care']/n, s['build']/n))
print('AUDIT DONE', flush=True)

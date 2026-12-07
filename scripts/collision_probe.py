"""Same-turn coordination probe: how much do the mutually-blind unit heads
collide? Measures on the champion in its busiest contexts (ref estates,
~7 hands): (a) duplicated (verb,target) intents per turn, (b) on-tile
executions wasted because another unit already did the job (arrived at an
already-tended/cared tile)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from kfarm.rl import spec
from kfarm.rl.net import ModelConfig
from kfarm.rl.net import KfarmNet2
from kfarm.rl.torch_env import TorchVecEnv, U

ck = torch.load('runs/expV2ref/checkpoint_latest.pt', map_location='cpu', weights_only=True)
st = ck['model'] if 'model' in ck else ck
st = {(k[10:] if k.startswith('_orig_mod.') else k): v for k, v in st.items()}
net = KfarmNet2(ModelConfig(arch='v2', board_grid=5, embed_dim=128, depth=4,
                            n_heads=8, mixture_k=4, amount_stats='sampled')).cuda()
net.load_state_dict(st); net.eval()
print('champion ckpt update', ck.get('update_idx','?'), flush=True)
torch.manual_seed(0)
env = TorchVecEnv(96, device='cuda', reward_mode='econ', seed=31, obs_mode='v2',
                  ref_state_bank='bc/states/ref_states_v1.pt', ref_state_frac=1.0,
                  compile_unit=False, compile_obs=False, compile_step=False)
obs, masks = env.reset()
tot = dict(acting=0, dup_intent=0, exec_=0, wasted_exec=0, turns=0)
TEND = (spec.V_WATER, spec.V_FEED)   # tended-flag verbs
with torch.no_grad():
    for t in range(96):                 # 4 in-game days
        out = net.act(obs, masks)
        a = out.actions
        R = a['unit_gate'].shape[0]
        on = (a['unit_gate'] > 0)
        verb, tgt = a['unit_verb'], a['unit_target']
        # (a) duplicate intents per seat-turn: same (verb,target) among acting units
        key = torch.where(on, verb * 100 + tgt, torch.full_like(verb, -1))
        for r in range(R):
            k = key[r][key[r] >= 0]
            tot.setdefault('x', 0)
            tot['dup_intent'] += int(k.numel() - torch.unique(k).numel())
        tot['acting'] += int(on.sum())
        # (b) wasted executions: on-target WATER/FEED/CARE onto already-done tiles
        ut = obs['unit_tile'].reshape(R, U)
        on_tgt = on & (ut == tgt)
        tend = env.tended.reshape(R, -1)
        care = env.cared.reshape(R, -1)
        for vset, flag in ((TEND, tend), ((spec.V_CARE,), care)):
            m = on_tgt & torch.isin(verb, torch.tensor(vset, device=verb.device))
            if m.any():
                done = flag.gather(1, tgt.clamp(min=0))
                tot['exec_'] += int(m.sum())
                tot['wasted_exec'] += int((m & done).sum())
        tot['turns'] += R
        obs, masks, *_ = env.step(out.actions)
print('per seat-turn: acting units=%.2f  duplicate (verb,target) intents=%.3f (%.1f%% of acting)' % (
    tot['acting']/tot['turns'], tot['dup_intent']/tot['turns'],
    100*tot['dup_intent']/max(tot['acting'],1)))
print('tend/care executions=%d  wasted (already done on arrival)=%d (%.1f%%)' % (
    tot['exec_'], tot['wasted_exec'], 100*tot['wasted_exec']/max(tot['exec_'],1)))
print('PROBE DONE', flush=True)

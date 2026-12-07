"""Fork surgery: re-open the champion's dead animal-buy gates.

The husbandry probe measured ZERO proposed buy commits in 11,504
seat-steps -- a gate that never proposes can never feel a reward change,
so the stream-premium runs fork with head_animal_gate 'yes' biases reset
to the init value -3.0 (~5%/turn proposals). Weights and every other
parameter keep their learned values.

Usage: python scripts/gate_surgery.py <in.pt> <out.pt>
"""

import sys

import torch

sys.path.insert(0, ".")

from kfarm.rl.net import ModelConfig
from kfarm.rl.net import KfarmNet2

src, dst = sys.argv[1], sys.argv[2]
ck = torch.load(src, map_location="cpu", weights_only=False)
state = ck["model"] if isinstance(ck, dict) and "model" in ck else ck

# NOTE (measured): the champion's gate BIASES sat at -3.05, barely off
# init -- the closure lives in the learned WEIGHTS (context-dependent
# logits). A bias reset is a no-op; transplant the ENTIRE fresh-init
# head (up + out) so the gate proposes at init rates in every context.
torch.manual_seed(0)
fresh = KfarmNet2(ModelConfig(arch="v2", board_grid=5, embed_dim=128,
                              depth=4, n_heads=8, mixture_k=4,
                              amount_stats="sampled", aux_margin=False))
donor = {k: v for k, v in fresh.state_dict().items()
         if k.startswith("head_animal_gate.")}
assert donor, "no head_animal_gate params in fresh net"

def transplant(sd, name):
    pref = ""
    for k in sd:
        if k.endswith("head_animal_gate.out.bias"):
            pref = k[: -len("head_animal_gate.out.bias")]
            break
    n = 0
    for k, v in donor.items():
        full = pref + k
        old = sd[full]
        print(f"[{name}] {full}: |old|={old.norm():.3f} -> |fresh|={v.norm():.3f}")
        sd[full] = v.clone()
        n += 1
    assert n >= 2, n
    return n


n = transplant(state, "model")
# last_best is the teacher for KL + the promotion opponent: leaving its
# gate closed would (a) pull the fresh gate shut via teacher KL and
# (b) rate the student against a herdless champion. Same donor head.
if isinstance(ck, dict) and isinstance(ck.get("last_best"), dict):
    n += transplant(ck["last_best"], "last_best")

torch.save(ck, dst)
print(f"saved {dst} ({n} tensors transplanted)")

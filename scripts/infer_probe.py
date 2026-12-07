"""How much of the opponent's HIDDEN state is recoverable from public info?

The only hidden opponent state is the private block: shed, seeds, carried.
Everything else -- both boards tile-by-tile, money, hands, market inventory,
prices, shops -- is public. Two public channels close over the hidden stock:

  LEDGER   sells add to market inventory, buys remove, and the town drain is
           a deterministic function of public state (shops @ shop_demand on
           t%4==0, center_demand on t%24==0, no clamp -- inventory may go
           negative, so the arithmetic stays exact even in scarcity). Hence
             their_net_sells_p = d(minv_p) + drain_p - my_net_sells_p
           with zero noise, since I know my own flows exactly.
  BOARD    their production is visible: every harvest/collect is a yieldu
           decrease on their (public) board with one of their (public) units
           on or next to the tile; plant decay past lifespan is publicly
           reconstructible from max_lifespan_step and subtracted.

  estimated holdings = cumulative board production - cumulative net sells

Runs the champion in mirror and scores that estimator against ground truth
(shed + carried, products only). "My" net flows are taken from my own true
conservation (production - d(holdings)), which a deployed agent knows exactly.

Blind spots deliberately not modelled (they bound what a real feature could
do): animals sitting in their shed (visible only at placement), seed counts,
harvest-vs-death attribution when a unit stands on a dying tile, and a
possible one-step offset in the decay reconstruction.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch

from kfarm.constants import PRODUCTS
from kfarm.rl.config import TrainConfig
from kfarm.rl.net import KfarmNet2
from kfarm.rl.torch_env import TorchVecEnv, K_PLANT, NP, FERT, WHEAT

CKPT = sys.argv[1] if len(sys.argv) > 1 else "runs/h64_export.pt"
N = int(sys.argv[2]) if len(sys.argv) > 2 else 8
# diagnostic switches: "nonear" counts every yieldu decrease as production
# (no unit-presence gating), "nofert" drops the manure channel
FLAGS = set(sys.argv[3].split(",")) if len(sys.argv) > 3 else set()
STEPS = 719

cfg = TrainConfig.from_yaml("configs/prodphi_ladderref.yaml")
net = KfarmNet2(cfg.model)
ck = torch.load(CKPT, map_location="cpu", weights_only=True)
st = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
net.load_state_dict({(k[len("_orig_mod."):] if k.startswith("_orig_mod.") else k): v
                     for k, v in st.items()}, strict=False)
net.eval()

env = TorchVecEnv(N, device="cpu", obs_mode="v2", market_mode="fast",
                  compile_unit=False, compile_obs=False, compile_step=False,
                  seed=17, stagger=False)
obs, masks = env.reset()
G = env.kind.shape[-1]

CROP2P = torch.tensor([PRODUCTS.index(c) for c in
                       ("WHEAT", "CARROT", "TOMATO", "STRAWBERRY", "MELON")])
ANIM2P = torch.tensor([PRODUCTS.index(p) for p in ("EGG", "MILK", "WOOL")])
ARANGE_G = torch.arange(G)


def truth_holdings():
    """shed + carried, products only -> [N, 2, NP] float"""
    return (env.shed[:, :, :NP] + env.uinv[:, :, :, :NP].sum(2)).float()


def units_on(pos):
    """[N,2,U] tile ids -> [N,2,G] bool, any unit of the seat on the tile"""
    return (pos.unsqueeze(-1) == ARANGE_G).any(2)


snap = dict(yieldu=env.yieldu.clone(), kind=env.kind.clone(),
            crop=env.crop.clone(), animal=env.animal.clone(),
            fert=env.fert_avail.clone(), pos=env.pos.clone(),
            minv=env.minv.clone(), life=env.lifespan.clone(),
            tended=env.tended.clone(), funtil=env.fert_until.clone(),
            step=env._step_t.clone(), hold=truth_holdings())
est = torch.zeros(N, 2, NP)
err_sum = torch.zeros(NP)
sgn_sum = torch.zeros(NP)
tru_sum = torch.zeros(NP)
within = torch.zeros(2)                     # turns with total error <=2u, <=5u
n_turns = 0
worst = 0.0

with torch.no_grad():
    for t in range(STEPS):
        out = net.act(obs, masks, deterministic=True)
        obs, masks, r, d, i = env.step(out.actions)

        # ---- board production events, from PUBLIC state only ----
        dy = (snap["yieldu"] - env.yieldu).clamp(min=0).float()
        st_now = snap["step"].view(N, 1, 1) + 1
        decay = ((snap["kind"] == K_PLANT) & (snap["life"] >= 0)
                 & (st_now >= snap["life"])
                 & ((st_now - snap["life"]) % 2 == 0)).float()
        dy = (dy - decay).clamp(min=0)
        near = units_on(snap["pos"]) | units_on(env.pos)
        died = (snap["animal"] > 0) & (env.animal == 0)
        # a plant that DIES also loses its yieldu, and with 9 units on a
        # dense board the presence gate false-fires; death is publicly
        # distinguishable -- it converts the tile to WEED (decay path and
        # weed spawns alike), while a harvest leaves PLANT or EMPTY.
        from kfarm.rl.torch_env import K_WEED
        weeded = (snap["kind"] == K_PLANT) & (env.kind == K_WEED)
        died = died | weeded
        gate = ~died if "nonear" in FLAGS else (near & ~died)
        take = dy * gate.float()
        pidx = torch.where(snap["kind"] == K_PLANT,
                           CROP2P[snap["crop"].clamp(0, 4)],
                           ANIM2P[(snap["animal"] - 1).clamp(0, 2)])
        prod_now = torch.zeros(N, 2, NP)
        prod_now.scatter_add_(2, pidx.reshape(N, 2, -1), take.reshape(N, 2, -1))
        if "nofert" not in FLAGS:
            prod_now[:, :, FERT] += (snap["fert"] & ~env.fert_avail
                                     & near).float().sum(-1)
        # CONSUMPTION, both publicly visible on the board (found by tracing:
        # 149 wheat units left holdings marketlessly in one game -- animals
        # EAT wheat). FEED flips fed_today on the animal tile and burns one
        # WHEAT; FERTILIZE raises fertilized_until_day and burns one FERT.
        fed = ((snap["animal"] > 0) & ~snap["tended"]
               & env.tended).float().sum(-1)
        prod_now[:, :, WHEAT] -= fed
        ferted = ((snap["kind"] == K_PLANT)
                  & (env.fert_until > snap["funtil"])).float().sum(-1)
        prod_now[:, :, FERT] -= ferted

        # ---- market ledger, PUBLIC ----
        tt = int(snap["step"][0]) + 1
        drain = torch.zeros(N, NP)
        if tt % 4 == 0:
            drain += env.shops.float() @ env.shop_demand.float()
        if tt % 24 == 0:
            drain += env.center_demand.float()
        net_total = (env.minv - snap["minv"]).float() + drain   # sells - buys

        # each seat's own TRUE net flow (a deployed agent knows its own):
        th = truth_holdings()
        true_net = prod_now - (th - snap["hold"])               # per seat
        # estimate each opponent: their net = total - my true net
        for s in (0, 1):
            est[:, s] += prod_now[:, s] - (net_total - true_net[:, 1 - s])

        e1 = (est[:, 1] - th[:, 1]).abs()
        err_sum += e1.mean(0)
        sgn_sum += (est[:, 1] - th[:, 1]).mean(0)
        tru_sum += th[:, 1].mean(0)
        tot_e = e1.sum(-1)
        within[0] += float((tot_e <= 2).float().mean())
        within[1] += float((tot_e <= 5).float().mean())
        worst = max(worst, float(tot_e.max()))
        n_turns += 1

        snap = dict(yieldu=env.yieldu.clone(), kind=env.kind.clone(),
                    crop=env.crop.clone(), animal=env.animal.clone(),
                    fert=env.fert_avail.clone(), pos=env.pos.clone(),
                    minv=env.minv.clone(), life=env.lifespan.clone(),
                    tended=env.tended.clone(), funtil=env.fert_until.clone(),
                    step=env._step_t.clone(), hold=th)

print(f"{CKPT}, {N} mirror games, {n_turns} turns\n")
print(f"{'product':<12} {'true holdings u/turn':>21} {'est error u/turn':>17} {'recovered':>10}")
for p in range(NP):
    tr = float(tru_sum[p]) / n_turns
    er = float(err_sum[p]) / n_turns
    rec = f"{100 * (1 - er / tr):>9.0f}%" if tr > 0.5 else f"{'-':>10}"
    sg = float(sgn_sum[p]) / n_turns
    print(f"{PRODUCTS[p]:<12} {tr:>21.1f} {er:>17.2f} {rec}  signed {sg:+9.1f}")
te, tt_ = float(err_sum.sum()) / n_turns, float(tru_sum.sum()) / n_turns
print(f"\nTOTAL: error {te:.1f}u vs true stock {tt_:.1f}u per turn "
      f"-> {100 * (1 - te / max(tt_, 1e-9)):.0f}% recovered "
      f"(the actor today sees zeros = 0%)")
print(f"turns with total error <=2u: {100 * within[0] / n_turns:.0f}%   "
      f"<=5u: {100 * within[1] / n_turns:.0f}%   worst single turn: {worst:.0f}u")

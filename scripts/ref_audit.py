"""What do the TOP reference agents actually own? (the other half of farm_audit)

Reads recorded official-engine episodes and reports, per agent name, the
end-of-game farm composition: money, quadrants, animals by type, crop mix,
hands — plus WHEN land and animals were acquired. Pure dict parsing; no
torch, no env, no policy.

Compare directly against scripts/farm_audit.py output for our checkpoints.

Usage: ref_audit.py <episode_dir> [n_episodes]
"""
import glob
import pickle
import sys
from collections import Counter, defaultdict
from pathlib import Path

EP_DIR = sys.argv[1]
LIMIT = int(sys.argv[2]) if len(sys.argv) > 2 else 40


def _to_plain(x):
    if hasattr(x, "items"):
        return {k: _to_plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_to_plain(v) for v in x]
    return x


def farm_composition(farm):
    """-> (quads, hands, Counter(animals), Counter(crops), n_plant_tiles)"""
    animals, crops = Counter(), Counter()
    for row in farm["tiles"]:
        for tile in row:
            if tile is None or tile == "LOCKED":
                continue
            kind = tile.get("kind")
            if kind == "PLANT":
                crops[tile.get("crop", "?")] += 1
            elif kind in ("COOP", "PASTURE"):
                a = tile.get("animal")
                if a:
                    animals[a] += 1
    return (max(1, len(farm.get("unlocked_quadrants", ["NW"]))),
            len(farm.get("hands", [])), animals, crops, sum(crops.values()))


agg = defaultdict(lambda: dict(
    n=0, money=0.0, quads=0.0, hands=0.0, plants=0.0,
    animals=Counter(), crops=Counter(),
    first_land=[], first_animal=[], peak_animals=0.0))

files = sorted(glob.glob(str(Path(EP_DIR) / "*.pkl")))[:LIMIT]
print(f"===== REFERENCE AGENT AUDIT — {len(files)} episodes from {EP_DIR} =====")
for path in files:
    name = Path(path).stem                       # e.g. bea_vs_cleo_s1014
    parts = name.split("_vs_")
    seat_names = [parts[0], parts[1].rsplit("_s", 1)[0]] if len(parts) == 2 \
        else ["seat0", "seat1"]
    try:
        steps = pickle.load(open(path, "rb"))["steps"]
    except Exception as exc:                     # corrupt/partial file
        print(f"  skip {name}: {exc}")
        continue

    first_land = [None, None]
    first_animal = [None, None]
    peak_animals = [0, 0]
    for t in range(0, len(steps), 12):           # sample every 12 turns
        try:
            obs = _to_plain(steps[t][0]["obs"])
        except Exception:
            continue
        for s, farm in enumerate(obs.get("farms", [])):
            q, _, animals, _, _ = farm_composition(farm)
            na = sum(animals.values())
            peak_animals[s] = max(peak_animals[s], na)
            if q > 1 and first_land[s] is None:
                first_land[s] = t
            if na > 0 and first_animal[s] is None:
                first_animal[s] = t

    obs = _to_plain(steps[-1][0]["obs"])
    for s, farm in enumerate(obs.get("farms", [])):
        a = agg[seat_names[s]]
        q, hands, animals, crops, nplant = farm_composition(farm)
        a["n"] += 1
        a["money"] += float(farm["money"])
        a["quads"] += q
        a["hands"] += hands
        a["plants"] += nplant
        a["animals"] += animals
        a["crops"] += crops
        a["peak_animals"] += peak_animals[s]
        if first_land[s] is not None:
            a["first_land"].append(first_land[s])
        if first_animal[s] is not None:
            a["first_animal"].append(first_animal[s])

for name, a in sorted(agg.items(), key=lambda kv: -kv[1]["money"] / max(kv[1]["n"], 1)):
    n = max(a["n"], 1)
    mean = lambda xs: (sum(xs) / len(xs)) if xs else float("nan")
    print(f"\n--- {name}  ({a['n']} games) ---")
    print(f"  final money      : {a['money'] / n:,.0f}")
    print(f"  quadrants        : {a['quads'] / n:.2f}   hands: {a['hands'] / n:.2f}")
    print(f"  animals at end   : {sum(a['animals'].values()) / n:.2f}  "
          f"peak during game: {a['peak_animals'] / n:.2f}  "
          f"{ {k: round(v / n, 2) for k, v in a['animals'].most_common()} }")
    print(f"  planted tiles    : {a['plants'] / n:.2f}  "
          f"{ {k: round(v / n, 2) for k, v in a['crops'].most_common()} }")
    print(f"  first land turn  : {mean(a['first_land']):.0f}   "
          f"first animal turn: {mean(a['first_animal']):.0f}")
print("\nREF AUDIT DONE")

"""How many episodes in a shard set have a seat that reached 4 quadrants?

gpub channel 8 is seat 0's quad count / 4, channel 9 is seat 1's. mmap keeps
this to a few MB per shard instead of loading the whole thing.
Usage: scan_quads.py <shard dir> [stride] [offset]
"""
import glob, os, sys
import torch

d = sys.argv[1]
stride = int(sys.argv[2]) if len(sys.argv) > 2 else 1
off = int(sys.argv[3]) if len(sys.argv) > 3 else 0
files = sorted(glob.glob(os.path.join(d, "*.pt")))[off::stride]
n = seats4 = eps4 = 0
both = 0
hist = {}
for f in files:
    try:
        sh = torch.load(f, map_location="cpu", weights_only=False, mmap=True)
    except Exception:
        sh = torch.load(f, map_location="cpu", weights_only=False)
    g = sh["obs"]["gpub"]
    q = (g[..., 8:10].float() * 4).round().reshape(-1, 2).amax(0)
    q0, q1 = int(q[0]), int(q[1])
    hist[(q0, q1)] = hist.get((q0, q1), 0) + 1
    n += 1
    s = (q0 == 4) + (q1 == 4)
    seats4 += s
    if s: eps4 += 1
    if s == 2: both += 1
print("scanned %d episodes: %d with a 4-quad seat (%d seats, %d both)" % (n, eps4, seats4, both))
print("max-quads pairs:", dict(sorted(hist.items(), key=lambda kv: -kv[1])[:8]))

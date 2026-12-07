"""Summary of a start-state bank: size, days, quads owned by day."""
import sys

import torch

b = torch.load(sys.argv[1])
q = b["quads"].long()                       # [n, 2] seats
d = b["day"].long()
print("states", q.shape[0], "day range", int(d.min()), "..", int(d.max()))
for k in (1, 2, 3, 4):
    print("seats owning %d quads: %.1f%%" % (k, 100 * float((q == k).float().mean())))
for day in sorted(set(d.tolist())):
    m = d == day
    qd = q[m].float()
    print("day %2d: %4d states, mean quads %.2f, seats with 4 quads %.1f%%, mean money %.0f"
          % (day, int(m.sum()), float(qd.mean()), 100 * float((q[m] == 4).float().mean()),
             float(b["money"][m].float().mean())))
print("BANK SUMMARY DONE")

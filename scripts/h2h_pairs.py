"""Emit the pairs of a round robin, one per line: 'A=path B=path'.
Usage: h2h_pairs.py NAME=path ... [--anchor NAME]"""
import itertools, sys
args = sys.argv[1:]
anchor = ""
if "--anchor" in args:
    i = args.index("--anchor"); anchor = args[i + 1]; args = args[:i] + args[i + 2:]
for a, b in itertools.combinations(args, 2):
    if anchor and anchor not in (a.split("=")[0], b.split("=")[0]):
        continue
    print(a, b)

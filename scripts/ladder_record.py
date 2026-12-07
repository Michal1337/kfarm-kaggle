"""Our actual ladder record, straight from Kaggle.

The competition's EpisodeService still answers ListEpisodes for any submission
id, no auth required, and every episode carries both agents' final money, both
team ids, and the rating before/after. GetEpisodeReplay is 404 on this
competition, so there are no trajectories -- but the match record is enough to
answer the questions our offline metrics keep getting wrong:

  * who do we actually play, and how strong are they
  * do we lose narrowly or get buried
  * does a checkpoint that wins 98% of self-play games win anything real

Usage:  ladder_record.py [--json out.json]
"""

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import requests

COMP = "kaggriculture"
BASE = "https://www.kaggle.com/api/i/competitions.EpisodeService/"
CRED = Path.home() / ".kaggle" / "kaggle.json"


def session():
    s = requests.Session()
    s.headers["User-Agent"] = "Mozilla/5.0"
    return s


def my_submissions(s, auth):
    r = s.get(f"https://www.kaggle.com/api/v1/competitions/submissions/list/{COMP}",
              auth=auth, timeout=120)
    r.raise_for_status()
    d = r.json()
    return d if isinstance(d, list) else d.get("submissions", [])


def episodes_for(s, sub_id, tries=6):
    """The endpoint 429s after ~15 rapid calls; back off rather than lose subs."""
    delay = 2.0
    for k in range(tries):
        r = s.post(BASE + "ListEpisodes", json={"submissionId": int(sub_id)},
                   timeout=180)
        if r.status_code != 429:
            r.raise_for_status()
            return r.json()
        time.sleep(delay)
        delay *= 2
    r.raise_for_status()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=None, help="dump the raw per-game rows")
    args = ap.parse_args()

    cred = json.loads(CRED.read_text())
    auth = (cred["username"], cred["key"])
    s = session()

    subs = my_submissions(s, auth)
    print(f"{len(subs)} submissions on {COMP}\n", flush=True)

    names = {}          # teamId -> name
    rows = []           # one per game
    per_sub = defaultdict(list)

    for sub in subs:
        sid = sub["ref"]
        try:
            d = episodes_for(s, sid)
        except Exception as exc:
            print(f"  {sub['fileName']}: {exc}")
            continue
        names.update({t["id"]: t.get("teamName") for t in d.get("teams", [])})
        for ep in d.get("episodes", []):
            ag = ep.get("agents", [])
            mine = next((a for a in ag if a.get("submissionId") == sid), None)
            opp = next((a for a in ag if a.get("submissionId") != sid), None)
            if mine is None or opp is None or ep.get("state") != "COMPLETED":
                continue
            if mine.get("reward") is None or opp.get("reward") is None:
                continue          # errored / still running
            row = {
                "sub": sub["fileName"],
                "sub_id": sid,
                "lb": float(sub.get("publicScore") or 0),
                "desc": (sub.get("description") or "")[:90],
                "ep": ep["id"],
                "seat": mine.get("index", 0),
                "my_money": mine["reward"],
                "opp_money": opp["reward"],
                "opp_team": opp.get("teamId"),
                "opp_rating": opp.get("initialScore"),
                "my_before": mine.get("initialScore"),
                "my_after": mine.get("updatedScore"),
            }
            rows.append(row)
            per_sub[sub["fileName"]].append(row)

    if not rows:
        sys.exit("no completed episodes returned")

    print(f"{'submission':<22} {'LB':>7} {'games':>6} {'win%':>6} "
          f"{'my money':>9} {'opp money':>9} {'opp rating':>10} {'rating drift':>12}")
    order = {s["fileName"]: s for s in subs}
    for fn, gs in sorted(per_sub.items(),
                         key=lambda kv: -float(order[kv[0]].get("publicScore") or 0)):
        w = sum(g["my_money"] > g["opp_money"] for g in gs)
        t = sum(g["my_money"] == g["opp_money"] for g in gs)
        mm = sum(g["my_money"] for g in gs) / len(gs)
        om = sum(g["opp_money"] for g in gs) / len(gs)
        orr = [g["opp_rating"] for g in gs if g["opp_rating"]]
        drift = [g["my_after"] - g["my_before"] for g in gs
                 if g["my_after"] and g["my_before"]]
        print(f"{fn:<22} {order[fn].get('publicScore') or '-':>7} {len(gs):>6} "
              f"{100 * (w + 0.5 * t) / len(gs):>6.1f} {mm:>9.0f} {om:>9.0f} "
              f"{(sum(orr) / len(orr) if orr else 0):>10.0f} "
              f"{(sum(drift) / len(drift) if drift else 0):>+12.1f}")

    # who beats us, and by how much
    print(f"\n{'opponent':<28} {'games':>6} {'their w%':>9} {'their money':>12} "
          f"{'ours':>9}")
    by_opp = defaultdict(list)
    for g in rows:
        by_opp[g["opp_team"]].append(g)
    for tid, gs in sorted(by_opp.items(), key=lambda kv: -len(kv[1]))[:15]:
        w = sum(g["opp_money"] > g["my_money"] for g in gs)
        print(f"{(names.get(tid) or tid):<28.28} {len(gs):>6} "
              f"{100 * w / len(gs):>9.1f} "
              f"{sum(g['opp_money'] for g in gs) / len(gs):>12.0f} "
              f"{sum(g['my_money'] for g in gs) / len(gs):>9.0f}")

    if args.json:
        Path(args.json).write_text(json.dumps(
            {"rows": rows, "teams": {str(k): v for k, v in names.items()}}, indent=1))
        print(f"\nwrote {args.json}: {len(rows)} games")


if __name__ == "__main__":
    main()

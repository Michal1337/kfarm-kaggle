"""List the top teams' live submissions and every game they played, deduplicated.

Kaggle's ListEpisodes answers for any submission id. Seeds: our own latest
submissions -- their opponents reveal the top teams' submission ids. For each
top team the submissions seen in the last --days days are its live ones (two
per team); each is listed in full and the games are merged by episode id, so a
game two top teams played against each other, or two submissions of one team,
counts once.

Usage: top_subs_list.py TEAMS_JSON OUT_JSON [--days 2] [--seeds 4]
"""
import argparse
import collections
import datetime as dt
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ladder_record import session, my_submissions, episodes_for, CRED   # noqa: E402

OUR_TEAM = 16718819


def when(ep):
    return ep.get("createTime") or ep.get("endTime") or ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("teams")
    ap.add_argument("out")
    ap.add_argument("--days", type=float, default=2.0)
    ap.add_argument("--seeds", type=int, default=4)
    a = ap.parse_args()
    top = json.load(open(a.teams, encoding="utf-8"))
    top_ids = {int(t["teamId"]): t["teamName"] for t in top if int(t["teamId"]) != OUR_TEAM}

    cred = json.loads(CRED.read_text())
    s = session()
    subs = my_submissions(s, (cred["username"], cred["key"]))
    subs.sort(key=lambda x: x.get("date") or "", reverse=True)
    seen = collections.defaultdict(lambda: {"n": 0, "last": "", "team": None})
    for sub in subs[:a.seeds]:
        d = episodes_for(s, sub["ref"])
        for ep in d.get("episodes", []):
            for ag in ep.get("agents", []):
                tid = ag.get("teamId")
                if tid in top_ids:
                    x = seen[ag["submissionId"]]
                    x["n"] += 1; x["team"] = tid; x["last"] = max(x["last"], when(ep))
        print("seed %s: %d episodes" % (sub["ref"], len(d.get("episodes", []))), flush=True)
        time.sleep(2)

    now = dt.datetime.now(dt.timezone.utc)
    cutoff = (now - dt.timedelta(days=a.days)).isoformat()
    by_team = collections.defaultdict(list)
    for sid, x in seen.items():
        by_team[x["team"]].append((x["last"], sid, x["n"]))

    res = {"teams": {}, "episodes": {}}
    for tid, name in top_ids.items():
        live = sorted([t for t in by_team.get(tid, []) if t[0] >= cutoff], reverse=True)
        team = {"name": name, "subs": [], "episodes": []}
        ids = set()
        for last, sid, n in live:
            d = episodes_for(s, sid)
            eps = [e for e in d.get("episodes", []) if e.get("state") == "COMPLETED"]
            days = collections.Counter(when(e)[:10] for e in eps)
            team["subs"].append({"sub": sid, "last_seen_vs_us": last, "games_vs_us": n,
                                 "episodes": len(eps), "by_day": dict(sorted(days.items()))})
            for e in eps:
                ids.add(e["id"])
                if e["id"] not in res["episodes"]:
                    ag = e.get("agents", [])
                    res["episodes"][e["id"]] = {
                        "day": when(e)[:10],
                        "teams": [g.get("teamId") for g in ag],
                        "subs": [g.get("submissionId") for g in ag],
                        "reward": [g.get("reward") for g in ag]}
            time.sleep(2)
        team["episodes"] = sorted(ids)
        res["teams"][str(tid)] = team
        print("%-24s live subs %s  unique games %d  (%s)" % (
            name[:24], [x["sub"] for x in team["subs"]], len(ids),
            "; ".join("%s: %d" % (x["sub"], x["episodes"]) for x in team["subs"])), flush=True)

    json.dump(res, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    both_top = sum(1 for e in res["episodes"].values()
                   if sum(t in top_ids for t in e["teams"]) == 2)
    days = collections.Counter(e["day"] for e in res["episodes"].values())
    print("unique games over all top teams: %d  (both seats top teams: %d)" % (
        len(res["episodes"]), both_top))
    print("by day: " + ", ".join("%s %d" % kv for kv in sorted(days.items())))


if __name__ == "__main__":
    main()

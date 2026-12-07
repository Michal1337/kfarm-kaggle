"""Find every game played between two listed teams, deduplicated by episode id.

Starts from the submissions in a top_subs_list.py result, lists each one's games
(ListEpisodes), and follows every opponent submission that belongs to a listed
team -- older, retired submissions included -- until no new ones appear.
Nothing is downloaded; the result is the id list with day, teams, submissions
and final money per seat.

Usage: top6_crawl.py TOP_SUBS_JSON TEAMS_JSON OUT_JSON [--max-subs 200]
"""
import argparse
import collections
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ladder_record import session, episodes_for   # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("top_subs")
    ap.add_argument("teams")
    ap.add_argument("out")
    ap.add_argument("--max-subs", type=int, default=200)
    a = ap.parse_args()
    names = set(json.load(open(a.teams, encoding="utf-8")))
    src = json.load(open(a.top_subs, encoding="utf-8"))
    team_ids = {int(t): v["name"] for t, v in src["teams"].items() if v["name"] in names}
    queue = [x["sub"] for t, v in src["teams"].items() if int(t) in team_ids for x in v["subs"]]
    sub_team = {}
    for t, v in src["teams"].items():
        if int(t) in team_ids:
            for x in v["subs"]:
                sub_team[x["sub"]] = int(t)
    done, games = set(), {}
    s = session()
    while queue and len(done) < a.max_subs:
        sid = queue.pop(0)
        if sid in done:
            continue
        done.add(sid)
        for wait in (60, 120, 240, 480, 600, 600):
            try:
                d = episodes_for(s, sid)
                break
            except Exception as ex:                     # 429 after the helper's own backoff
                print("  %s: %s, waiting %d s" % (sid, str(ex)[:60], wait), flush=True)
                time.sleep(wait)
        else:
            raise SystemExit("ListEpisodes keeps refusing; partial result saved")
        eps = [e for e in d.get("episodes", []) if e.get("state") == "COMPLETED"]
        new_subs = 0
        for e in eps:
            ag = e.get("agents", [])
            for g in ag:
                if g.get("teamId") in team_ids:
                    sub_team[g["submissionId"]] = g["teamId"]
                    if g["submissionId"] not in done and g["submissionId"] not in queue:
                        queue.append(g["submissionId"]); new_subs += 1
            tids = [g.get("teamId") for g in ag]
            if len(tids) == 2 and all(t in team_ids for t in tids) and e["id"] not in games:
                games[e["id"]] = {"day": (e.get("createTime") or e.get("endTime") or "")[:10],
                                  "teams": [team_ids[t] for t in tids],
                                  "subs": [g.get("submissionId") for g in ag],
                                  "reward": [g.get("reward") for g in ag]}
        print("sub %s (%s): %d games, %d new top-6 subs found, top-6 v top-6 games so far %d" % (
            sid, team_ids.get(sub_team.get(sid), "?"), len(eps), new_subs, len(games)), flush=True)
        json.dump({"games": games, "subs": {str(k): team_ids[v] for k, v in sub_team.items()}},
                  open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        time.sleep(3)
    json.dump({"games": games, "subs": {str(k): team_ids[v] for k, v in sub_team.items()}},
              open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    days = collections.Counter(g["day"] for g in games.values())
    per_team = collections.Counter(n for g in games.values() for n in g["teams"])
    subs_per_team = collections.Counter(team_ids[v] for v in sub_team.values())
    print("subs listed %d, queue left %d" % (len(done), len(queue)))
    print("top-6 v top-6 games: %d" % len(games))
    print("by day: " + ", ".join("%s %d" % kv for kv in sorted(days.items())))
    print("games per team: " + ", ".join("%s %d" % kv for kv in per_team.most_common()))
    print("submissions per team: " + ", ".join("%s %d" % kv for kv in subs_per_team.most_common()))


if __name__ == "__main__":
    main()

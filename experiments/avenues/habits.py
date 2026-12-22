"""Each team's habits, from its own earlier games, as inputs beside extras.pkl (who could play corrected). The hub has no
coach of a game, so a team's habits carry over the summer at half weight, in place of the coach's.

Habits (decayed by 0.9 a game, pulled toward the league's mean of 2018-19 .. 2022-23 by three games, halved at a new season):
    first     of the players who took the place of a missing starter, the share who were the first reserve (most minutes of the bench)
    deep      ... the share who were third or deeper on the bench
    size      players with ten minutes or more in a game
    stint     mean length of a player's stint, seconds
    share     share of the team's minutes played by the five who started

Player inputs (zero for the last game's starters in the first two):
    fr_habit            first reserve, a starter missing: first - league
    deep_habit          third or deeper on the bench, a starter missing: deep - league
    rank_habit          a starter missing: (bench rank - 1) / 5 x (mean rank of those who took the place - league)
    tight_x_minutes     (league size - size) / 2 x minutes_long / 48;   tight_x_start: x start_long logit;   tight_x_prev: x started the last game
    stint_x_minutes     (stint - league) / 60 x minutes_long / 48;     stint_x_prev: x started the last game
    share_x_prev        (share - league) x 10 x started the last game

Written to extras_c.pkl: extras.pkl with these inputs added at the end.

Kept as the record behind "Every remaining avenue (22 December 2026)" in docs/method.md. It is not part of the spoke: the package
does not import it and the nightly update does not run it. It was written for the package as it stood during the search, before any
input it tests entered it: commit 539151c with experiments/package_21_december.patch. rounds.sh says how to run it."""
import os
import pickle
import sys
from collections import defaultdict

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import signals as A  # noqa: E402
from nba_depth_chart import hub  # noqa: E402

EXP = os.environ["DEPTH_CHART_SCRATCH"]; F = A.F; OPS = A.OPS; FADE, PRIOR, CARRY = 0.9, 3.0, 0.5
ex = pickle.loads(open(f"{EXP}/extras.pkl", "rb").read()); assert [o["key"] for o in OPS] == [e["key"] for e in ex["extras"]]


def bench_rank(o):
    b = np.flatnonzero(~o["prev"]); order = b[np.argsort(-o["feats"][b, F["minutes_long"]], kind="stable")]
    rank = np.zeros(len(o["prev"]), int); rank[order] = np.arange(1, len(order) + 1)
    return rank


# what each game showed, a result known only after it: fills by bench rank, rotation size, stint length, starters' share of minutes
stint = {}
for season in range(2019, 2025):
    s = hub.stints(season); s = s[s.game_id.str.startswith("002") & (s.start_time < 2880)]
    for (g, t), d in (s.end_time.clip(upper=2880) - s.start_time).groupby([s.game_id, s.team_id]):
        stint[(g, int(t))] = float(d.mean())
shown = []
for o in OPS:
    rank = bench_rank(o); fills = rank[o["started"] & ~o["prev"]] if len(o["missing"]) else np.zeros(0, int)
    m = A.MINS.get(o["key"], {}); mins = np.array(list(m.values())) if m else np.zeros(0)
    st = {int(p) for p in o["members"][o["started"]]}; tot = mins.sum()
    shown.append(dict(first=[float(r == 1) for r in fills], deep=[float(r >= 3) for r in fills], rank=[float(r) for r in fills],
                      size=float((mins >= 10).sum()) if m else None, stint=stint.get(o["key"]), share=sum(v for p, v in m.items() if p in st) / tot if tot > 0 else None))
fit = A.FIT
league = {k: np.mean([x for s, f in zip(shown, fit) if f for x in (s[k] if isinstance(s[k], list) else [s[k]]) if x is not None]) for k in ("first", "deep", "rank", "size", "stint", "share")}
print("league (2018-19 .. 2022-23):", {k: round(float(v), 4) for k, v in league.items()}, flush=True)

state = defaultdict(lambda: {k: [0.0, 0.0] for k in league}); season_of = {}; habits = [None] * len(OPS)
order = sorted(range(len(OPS)), key=lambda i: (OPS[i]["date"], OPS[i]["key"]))
by_date = defaultdict(list)
for i in order:
    by_date[OPS[i]["date"]].append(i)
for date in sorted(by_date):
    for i in by_date[date]:                                                                     # habits before the game
        t = OPS[i]["key"][1]; st = state[t]
        if season_of.get(t) not in (None, OPS[i]["season"]):
            for k in st:
                st[k] = [CARRY * st[k][0], CARRY * st[k][1]]
            season_of[t] = OPS[i]["season"]
        season_of.setdefault(t, OPS[i]["season"])
        habits[i] = {k: (st[k][0] + PRIOR * league[k]) / (st[k][1] + PRIOR) for k in league}
    for i in by_date[date]:                                                                     # then what the game showed
        st = state[OPS[i]["key"][1]]; s = shown[i]
        for k in ("first", "deep", "rank"):
            for x in s[k]:
                st[k] = [FADE * st[k][0] + x, FADE * st[k][1] + 1.0]
        for k in ("size", "stint", "share"):
            if s[k] is not None:
                st[k] = [FADE * st[k][0] + s[k], FADE * st[k][1] + 1.0]
new = ["fr_habit", "deep_habit", "rank_habit", "tight_x_minutes", "tight_x_start", "tight_x_prev", "stint_x_minutes", "stint_x_prev", "share_x_prev"]
spread = defaultdict(list)
for o, e, h in zip(OPS, ex["extras"], habits):
    rank = bench_rank(o); open_ = float(len(o["missing"]) > 0); inc = o["prev"].astype(float); ml = o["feats"][:, F["minutes_long"]] / 48
    p = np.clip(o["feats"][:, F["start_long"]], 0.01, 0.99); logit = np.log(p / (1 - p)); tight = (league["size"] - h["size"]) / 2
    stint_c = (h["stint"] - league["stint"]) / 60; share_c = (h["share"] - league["share"]) * 10
    cols = [open_ * (rank == 1) * (h["first"] - league["first"]), open_ * (rank >= 3) * (h["deep"] - league["deep"]),
            open_ * (rank > 0) * (rank - 1) / 5 * (h["rank"] - league["rank"]), tight * ml, tight * logit, tight * inc, stint_c * ml, stint_c * inc, share_c * inc]
    e["P"] = np.concatenate([e["P"], np.stack(cols, axis=1).astype(np.float32)], axis=1)
    for k in ("first", "deep", "size", "stint", "share"):
        spread[k].append(h[k])
ex["player"] = ex["player"] + new
pickle.dump(ex, open(f"{EXP}/extras_c.pkl", "wb"))
print("habits across openings (5%, 50%, 95%):", {k: [round(float(x), 3) for x in np.quantile(v, [0.05, 0.5, 0.95])] for k, v in spread.items()})
print("inputs", ex["player"])

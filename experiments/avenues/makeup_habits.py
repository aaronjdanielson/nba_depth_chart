"""Each team's habit of starting guards and bigs, from its own earlier starting fives (decayed by 0.9 a game, pulled toward the
league's mean of 2018-19 .. 2022-23 by three games, halved at a new season), as player inputs beside extras.pkl:
    guard_habit   listed guard or guard-forward x (the team's guards in a five - league)
    big_habit     listed forward-center or center x (the team's bigs in a five - league)
Written to extras_d.pkl.

Kept as the record behind "Every remaining avenue (22 December 2026)" in docs/method.md. It is not part of the spoke: the package
does not import it and the nightly update does not run it. It was written for the package as it stood during the search, before any
input it tests entered it: commit 539151c with experiments/package_21_december.patch. rounds.sh says how to run it."""
import os
import pickle
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.environ["DEPTH_CHART_REPO"])
from nba_depth_chart import chart as C  # noqa: E402

EXP = os.environ["DEPTH_CHART_SCRATCH"]; FADE, PRIOR, CARRY = 0.9, 3.0, 0.5
OPS = pickle.loads(open(f"{EXP}/base.pkl", "rb").read()); ex = pickle.loads(open(f"{EXP}/extras.pkl", "rb").read())
assert [o["key"] for o in OPS] == [e["key"] for e in ex["extras"]]
five = [C.build(o["roles"][o["started"]]).sum(0)[:2] for o in OPS]
league = np.mean([f for f, o in zip(five, OPS) if o["season"] <= 2023], axis=0); print("league guards, bigs in a five:", league.round(3))
state, season_of, habit = defaultdict(lambda: [np.zeros(2), 0.0]), {}, [None] * len(OPS)
by_date = defaultdict(list)
for i, o in enumerate(OPS):
    by_date[o["date"]].append(i)
for date in sorted(by_date):
    for i in by_date[date]:
        t = OPS[i]["key"][1]; st = state[t]
        if season_of.get(t, OPS[i]["season"]) != OPS[i]["season"]:
            st[0], st[1] = CARRY * st[0], CARRY * st[1]
        season_of[t] = OPS[i]["season"]; habit[i] = (st[0] + PRIOR * league) / (st[1] + PRIOR) - league
    for i in by_date[date]:
        st = state[OPS[i]["key"][1]]; st[0] = FADE * st[0] + five[i]; st[1] = FADE * st[1] + 1.0
for o, e, h in zip(OPS, ex["extras"], habit):
    b = C.build(o["roles"]); e["P"] = np.concatenate([e["P"], np.stack([b[:, 0] * h[0], b[:, 1] * h[1]], axis=1).astype(np.float32)], axis=1)
ex["player"] = ex["player"] + ["guard_habit", "big_habit"]
pickle.dump(ex, open(f"{EXP}/extras_d.pkl", "wb"))
print("habit spread (5%, 50%, 95%):", np.quantile(np.array(habit), [0.05, 0.5, 0.95], axis=0).round(3).tolist())

"""Where a form's loss on 2023-24 lies, against F0: by the team's game of the season, by whether one of the five that started
was back from an absence or new to the team, and by how many of the last game's starters were missing.

    where.py <form> [<form> ...]

Kept as the record behind "Every remaining avenue (22 December 2026)" in docs/method.md. It is not part of the spoke: the package
does not import it and the nightly update does not run it. It was written for the package as it stood during the search, before any
input it tests entered it: commit 539151c with experiments/package_21_december.patch. rounds.sh says how to run it."""
import os
import pickle
import sys

import numpy as np

sys.path.insert(0, os.environ["DEPTH_CHART_REPO"])
from nba_depth_chart import chart as C  # noqa: E402

R1 = os.environ["DEPTH_CHART_SCRATCH"]
ops = {o.key: o for o in pickle.loads(open(f"{R1}/ops.pkl", "rb").read()) if o.season == 2024}
pr = {p: k for k, p in enumerate(C.PRIORITY)}
forms = {n: pickle.loads(open(f"{R1}/{n}.pkl", "rb").read()) for n in ["F0"] + sys.argv[1:]}; keys = forms["F0"]["keys"]
L = {n: dict(zip(f["keys"], f["loss"])) for n, f in forms.items()}
games = {}
for k in sorted(keys, key=lambda k: (ops[k].date, k)):                                          # the team's game of the season, among openings
    games[k] = sum(1 for g in games if g[1] == k[1]) + 1
def tag(k):
    o = ops[k]; s = o.started
    return dict(game=("1-10" if games[k] <= 10 else "11-30" if games[k] <= 30 else "31-60" if games[k] <= 60 else "61+"),
                back=("a starter back from an absence" if (o.prior[s, pr["returning"]] > 0).any() else "no starter back"),
                new=("a starter new to the team" if (o.prior[s, pr["new_team"]] > 0).any() else "no starter new"),
                missing=f"missing {min(int(5 - o.prior[:, pr['prev_started']].sum()), 2)}{'+' if 5 - o.prior[:, pr['prev_started']].sum() >= 2 else ''}")
T = {k: tag(k) for k in keys}
for dim in ("game", "back", "new", "missing"):
    vals = sorted({t[dim] for t in T.values()}, key=lambda v: (len(v), v))
    print(f"\n{dim:8s} {'openings':>8s} " + " ".join(f"{n:>8s}" for n in forms) + "   change against F0")
    for v in vals:
        ks = [k for k in keys if T[k][dim] == v]; m = {n: np.mean([L[n][k] for k in ks]) for n in forms}
        print(f"  {v:34s} {len(ks):6d} " + " ".join(f"{m[n]:8.4f}" for n in forms) + "   " + " ".join(f"{m[n] - m['F0']:+.4f}" for n in forms if n != "F0"))

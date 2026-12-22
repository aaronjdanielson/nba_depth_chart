"""With one starter of the last game missing and the other four starting again (2023-24), who took the place, against the
form's chances. For each opening: the chance the form gives the player who started, its rank among the bench, and some facts about
him and about the form's favourite.

    enters.py <form>_lp.pkl        (fit.py with SAVE_LP=1 writes it)

Kept as the record behind "Every remaining avenue (22 December 2026)" in docs/method.md. It is not part of the spoke: the package
does not import it and the nightly update does not run it. It was written for the package as it stood during the search, before any
input it tests entered it: commit 539151c with experiments/package_21_december.patch. rounds.sh says how to run it."""
import os
import pickle
import sys

import numpy as np

sys.path.insert(0, os.environ["DEPTH_CHART_REPO"])
from nba_depth_chart import chart as C  # noqa: E402

EXP = os.environ["DEPTH_CHART_SCRATCH"]
LP = pickle.loads(open(sys.argv[1], "rb").read())
base = {o["key"]: o for o in pickle.loads(open(f"{EXP}/base.pkl", "rb").read()) if o["season"] == 2024}
ops = {o.key: o for o in pickle.loads(open(f"{EXP}/ops.pkl", "rb").read()) if o.season == 2024}
F = C._F; pr = {p: k for k, p in enumerate(C.PRIORITY)}; va = {v: k for k, v in enumerate(C.VACANCY)}
pos = lambda roles: roles[:, :5] @ np.arange(5.0)                                                                                 # noqa: E731
rows = []
for k, b in base.items():
    K = b["prev"]; st = b["started"]
    if len(b["missing"]) != 1 or K.sum() != 4 or not st[K].all():
        continue
    o = ops[k]; Z = C.fives(len(K)); lp = LP[k].astype(np.float64); keep = (Z[:, K] == 1).all(1); cand = np.flatnonzero(~K)
    p = np.zeros(len(K));
    for row in np.flatnonzero(keep):
        p[np.flatnonzero((Z[row] == 1) & ~K)[0]] = np.exp(lp[row])
    p = p / p.sum(); r = int(np.flatnonzero(st & ~K)[0]); top = int(cand[np.argmax(p[cand])]); rank = int((p[cand] > p[r]).sum()) + 1
    mpos = pos(b["missing_roles"])[0]; d = np.abs(pos(o.roles) - mpos)
    # who started the last earlier game of this season the missing starter could not play (and the bench player could)
    past = b["past"]; members = list(b["members"]); last_without = None
    # past is over tonight's available players only; the missing player's own availability is not in it, so use the starts: a game
    # in which all four others started and the fifth starter was someone else is not enough. Use the vacancy input instead.
    rows.append(dict(p=p[r], rank=rank, n=len(cand), top_is=r == top, d_r=d[r], d_top=d[top], same_pos_r=d[r] < 0.5,
                     local_r=o.prior[r, pr["local_rate"]], local_top=o.prior[top, pr["local_rate"]], sgm_r=o.vacancy[r, va["starts_gained_missing"]],
                     sgm_top=o.vacancy[top, va["starts_gained_missing"]], min_r=o.feats[r, F["minutes_long"]], min_top=o.feats[top, F["minutes_long"]],
                     most_min_r=o.feats[r, F["minutes_long"]] >= o.feats[cand, F["minutes_long"]].max() - 1e-9,
                     behind_r=o.vacancy[r, va["behind_missing"]], behind_top=o.vacancy[top, va["behind_missing"]]))
R = {f: np.array([x[f] for x in rows]) for f in rows[0]}; n = len(rows)
print(f"{n} openings with one starter missing and the other four starting again; bench of {R['n'].mean():.1f} on average")
print(f"the form's chance for the player who started: mean {R['p'].mean():.3f}, median {np.median(R['p']):.3f}; log loss of the choice {-np.log(R['p']).mean():.3f}")
print("rank of the player who started: " + ", ".join(f"{j}: {100 * np.mean(R['rank'] == j):.1f}%" for j in (1, 2, 3)) + f", 4+: {100 * np.mean(R['rank'] >= 4):.1f}%")
print(f"he had the most minutes of the bench: {100 * R['most_min_r'].mean():.1f}%;  same listed position as the missing starter: {100 * R['same_pos_r'].mean():.1f}%")
print(f"positions from the missing starter: the one who started {R['d_r'].mean():.2f}, the form's favourite {R['d_top'].mean():.2f}")
miss = ~R["top_is"]
print(f"\nwhen the favourite was wrong ({miss.sum()}): the one who started against the favourite")
for f in ("local", "sgm", "min", "behind", "d"):
    print(f"  {f:8s} {R[f + '_r'][miss].mean():8.3f} {R[f + '_top'][miss].mean():8.3f}")
print(f"  had started this season (local rate > 0): {100 * np.mean(R['local_r'][miss] > 0):.1f}% against {100 * np.mean(R['local_top'][miss] > 0):.1f}%")
print(f"  the one who started had a lower minutes average than the favourite: {100 * np.mean(R['min_r'][miss] < R['min_top'][miss]):.1f}%")

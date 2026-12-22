"""Where the loss of 2023-24 lies, by how many of the last game's starters are missing and how many more the coach changed.

For each opening, the starters of the last game who can play tonight are K (|K| = 5 - missing). A five S keeps |S & K| of them; the
coach's changes are |K| - |S & K|. The log loss of the five that started splits exactly:
    -log P(S*) = -log P(coach changes = c*)  -  log P(S* | coach changes = c*)
the first: how many changes; the second: which, given how many. And the second splits again into who leaves (which of K are dropped)
and who comes in (given who leaves).

    changes.py [<form>_lp.pkl]    default: base.pkl (the recent-play form fitted to 2018-19 .. 2022-23); fit.py writes <form>_lp.pkl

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

EXP = os.environ["DEPTH_CHART_SCRATCH"]
ops = [o for o in pickle.loads(open(f"{EXP}/base.pkl", "rb").read()) if o["season"] == 2024]
if len(sys.argv) > 1:                                                                                    # another form's log chances, by key
    lp = pickle.loads(open(sys.argv[1], "rb").read())
    for o in ops:
        o["lp"] = lp[o["key"]]
rows = []
for o in ops:
    Z = C.fives(len(o["prev"])); K = o["prev"]; kept = Z @ K.astype(float); c = K.sum() - kept; lp = o["lp"].astype(np.float64); lp = lp - np.logaddexp.reduce(lp)
    y = o["y"]; cs = int(c[y]); p_c = np.array([np.exp(lp[c == j]).sum() for j in range(6)])
    # who leaves: the set of K dropped, as a key; who comes in: the rest
    drop = (Z[:, K] == 0); dkey = np.packbits(drop, axis=1) if K.sum() else np.zeros((len(Z), 1), np.uint8)
    same_drop = (dkey == dkey[y]).all(1); lp_drop = np.logaddexp.reduce(lp[same_drop]); lp_c = np.log(max(p_c[cs], 1e-300))
    rows.append(dict(miss=len(o["missing"]), avail_k=int(K.sum()), c=cs, loss=-lp[y], how_many=-lp_c, leave=-(lp_drop - lp_c), enter=-(lp[y] - lp_drop), p_c=p_c))
miss = np.array([r["miss"] for r in rows]); c = np.array([r["c"] for r in rows]); N = len(rows); tot = sum(r["loss"] for r in rows)
print(f"2023-24: {N} openings, mean loss {tot / N:.4f}")
print(f"{'missing':>7s} {'coach changes':>13s} {'openings':>8s} {'share of loss':>13s} {'loss':>6s} | {'how many':>8s} {'who leaves':>10s} {'who enters':>10s}")
groups = defaultdict(list)
for r in rows:
    groups[(min(r["miss"], 3), min(r["c"], 3))].append(r)
for k in sorted(groups):
    g = groups[k]; s = sum(r["loss"] for r in g)
    print(f"{('3+' if k[0] == 3 else k[0]):>7} {('3+' if k[1] == 3 else k[1]):>13} {len(g):8d} {100 * s / tot:12.1f}% {s / len(g):6.3f} | "
          f"{np.mean([r['how_many'] for r in g]):8.3f} {np.mean([r['leave'] for r in g]):10.3f} {np.mean([r['enter'] for r in g]):10.3f}")
print("\nThe number of coach changes, predicted (mean chance) against seen (share), by missing starters:")
for m in (0, 1, 2, 3):
    sel = [r for r in rows if min(r["miss"], 3) == m]
    if not sel:
        continue
    pred = np.mean([r["p_c"] for r in sel], axis=0); seen = np.bincount([min(r["c"], 5) for r in sel], minlength=6) / len(sel)
    print(f"  missing {('3+' if m == 3 else m)} ({len(sel)}): " + "  ".join(f"{j}: {100 * pred[j]:5.1f}% vs {100 * seen[j]:5.1f}%" for j in range(4)))
by = lambda f: sum(r[f] for r in rows) / tot                                                                                     # noqa: E731
print(f"\nShare of all loss: how many {100 * by('how_many'):.1f}%, who leaves {100 * by('leave'):.1f}%, who enters {100 * by('enter'):.1f}%")

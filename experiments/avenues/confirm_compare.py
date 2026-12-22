"""The confirmed form against the recent-play form on the same openings of one season (confirm_base_<s>.pkl and confirm_form_<s>.pkl,
written by confirm.py), with 90% intervals from resampling games (2000 draws, seed 0).

    confirm_compare.py <season>

Kept as the record behind "Every remaining avenue (22 December 2026)" in docs/method.md. It is not part of the spoke: the package
does not import it and the nightly update does not run it. It was written for the package as it stood during the search, before any
input it tests entered it: commit 539151c with experiments/package_21_december.patch. rounds.sh says how to run it."""
import os
import pickle
import sys

import numpy as np

R1 = os.environ["DEPTH_CHART_SCRATCH"]; s = sys.argv[1]
b, f = (pickle.loads(open(f"{R1}/confirm_{m}_{s}.pkl", "rb").read()) for m in ("base", "form"))
assert sorted(b["keys"]) == sorted(f["keys"]); at = {k: i for i, k in enumerate(b["keys"])}; ix = np.array([at[k] for k in f["keys"]])
lb, rb, case = b["loss"][ix], b["right"][ix], b["case"][ix]; lf, rf = f["loss"], f["right"]; d = lf - lb
games = np.array([k[0] for k in f["keys"]]); ug, inv = np.unique(games, return_inverse=True); m = np.bincount(inv).astype(float)
pick = np.random.default_rng(0).integers(0, len(ug), size=(2000, len(ug)))
ci = lambda x: np.quantile(np.bincount(inv, weights=x)[pick].sum(1) / m[pick].sum(1), [0.05, 0.95])                     # noqa: E731
print(f"season ending {s}: {len(d)} openings, {len(ug)} games")
print(f"  log loss: recent play {lb.mean():.4f}, chosen form {lf.mean():.4f}, change {d.mean():+.4f} [{ci(d)[0]:+.4f}, {ci(d)[1]:+.4f}]")
print(f"  most likely five right: {100 * rb.mean():.1f}% and {100 * rf.mean():.1f}%, change {100 * (rf - rb).mean():+.1f} points "
      f"[{100 * ci(rf - rb)[0]:+.1f}, {100 * ci(rf - rb)[1]:+.1f}]")
print(f"  geometric-mean chance of the five that started: {100 * np.exp(-lb.mean()):.1f}% and {100 * np.exp(-lf.mean()):.1f}%")
for c, name in ((0, "a starter missing"), (1, "all there, five changed"), (2, "unchanged")):
    k = case == c; print(f"  {name:24s} {k.sum():5d}: {lb[k].mean():.4f} -> {lf[k].mean():.4f} ({d[k].mean():+.4f})")

"""Each fitted form (fit.py, tune.py) against another on the same openings of 2023-24: the change in log loss with its 90% interval
from resampling games (2000 draws, seed 0), by case, in the share of fives right, and in the penalised loss of the fit.

    compare.py [--base NAME] F1 F2 ...      (F0, the base form without extra inputs, unless another is named)

Kept as the record behind "Every remaining avenue (22 December 2026)" in docs/method.md. It is not part of the spoke: the package
does not import it and the nightly update does not run it. It was written for the package as it stood during the search, before any
input it tests entered it: commit 539151c with experiments/package_21_december.patch. rounds.sh says how to run it."""
import os
import pickle
import sys

import numpy as np

R1 = os.environ["DEPTH_CHART_SCRATCH"]
EX = pickle.loads(open(f"{R1}/extras.pkl", "rb").read()); CASE = {e["key"]: c for e, c in zip(EX["extras"], EX["case"])}; del EX
load = lambda n: pickle.loads(open(f"{R1}/{n}.pkl", "rb").read())                                                             # noqa: E731
args = sys.argv[1:]; bname = "F0"
if args[:1] == ["--base"]:
    bname, args = args[1], args[2:]
base = load(bname); keys = base["keys"]; at = {k: i for i, k in enumerate(keys)}
games = np.array([k[0] for k in keys]); case = np.array([CASE[k] for k in keys]); ug, inv = np.unique(games, return_inverse=True)
pick = np.random.default_rng(0).integers(0, len(ug), size=(2000, len(ug))); m = np.bincount(inv, minlength=len(ug)).astype(float)


def interval(d):
    a = np.bincount(inv, weights=d, minlength=len(ug))
    return np.quantile(a[pick].sum(1) / m[pick].sum(1), [0.05, 0.95])


print(f"{bname}: 2023-24 loss {base['loss'].mean():.6f} (missing {base['loss'][case == 0].mean():.4f}, changed {base['loss'][case == 1].mean():.4f}, unchanged "
      f"{base['loss'][case == 2].mean():.4f}; {[(case == c).sum() for c in (0, 1, 2)]}), five right {100 * base['right'].mean():.2f}%, fit {base['fit_loss']:.7f}")
print(f"{'form':6s} {'loss':>9s} {'change':>10s} {'[90%]':>22s} | {'missing':>7s} {'changed':>7s} {'unchngd':>7s} | {'right':>6s} | {'fit':>9s} | new weights")
for n in args:
    f = load(n); ix = np.array([at[k] for k in f["keys"]]); loss = np.empty(len(keys)); loss[ix] = f["loss"]; right = np.empty(len(keys)); right[ix] = f["right"]
    d = loss - base["loss"]; lo, hi = interval(d); by = " ".join(f"{d[case == c].mean():+.4f}" for c in (0, 1, 2))
    new = ", ".join(f"{a} {b:+.3f}" for a, b in zip(f["names"], f["w"]) if a in f["want"])
    print(f"{n:6s} {loss.mean():.6f} {d.mean():+.6f} [{lo:+.6f}, {hi:+.6f}] | {by} | {100 * (right - base['right']).mean():+.2f} | {f['fit_loss'] - base['fit_loss']:+.6f}"
          f"{'' if f['converged'] else ' (not converged)'} | {new}")

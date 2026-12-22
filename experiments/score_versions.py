#!/usr/bin/env python3
"""Score stored chart versions on the openings of 2024-25 with the package, for the documents.

    score_versions.py <reference version> <version> [<version> ...]

Per version: log loss and five right, by group; first choice (one starter missing, the other four start); calibration of the
chances to start. Against the reference: the difference with a 90% interval from resampling games (2000 draws, seed 0), to six
decimals so that the documents round once.

Kept as the record behind the confirmation on 2024-25 in docs/method.md and docs/depth_chart.pdf. It is not part of the spoke:
the package does not import it and the nightly update does not run it. It scores the stored charts (artifacts/chart) with the package
as it is: python <this script> ..."""
import sys
from pathlib import Path

import numpy as np

REPO = str(Path(__file__).resolve().parents[1])
sys.path.insert(0, REPO)
from nba_depth_chart import chart as C  # noqa: E402
from nba_depth_chart.build import Inputs, version_dir  # noqa: E402


def detail(chart, ops):
    F = C._F; out = dict(loss=[], exact=[], group=[], first=[], game=[], p=[], y=[])
    for o in ops:
        s = o.prior[:, :len(chart.priority)] @ chart.priority + o.vacancy[:, :len(chart.vacancy)] @ chart.vacancy
        if o.opponent_build is not None:
            s = s + C.build(o.roles) @ (chart.opponent * (o.opponent_build - chart.opponent_mean))
        lp, Z = chart.log_probs(s, o.roles, pair=o.pair); y = int(np.flatnonzero((Z == o.started).all(1))[0])
        prev = o.feats[:, F["prev_started"]] > 0; st = o.started.astype(bool); nmiss, swaps = 5 - int(prev.sum()), int((prev & ~st).sum())
        first = np.nan
        if nmiss == 1 and swaps == 0:
            cand = np.flatnonzero((Z[:, prev] == 1).all(1)); first = float(cand[np.argmax(lp[cand])] == y)
        out["loss"].append(-lp[y]); out["exact"].append(float(np.argmax(lp) == y)); out["group"].append(0 if nmiss else (1 if swaps else 2))
        out["first"].append(first); out["game"].append(o.key[0]); out["p"].append(np.exp(lp) @ Z); out["y"].append(st)
    d = {k: np.array(v) for k, v in out.items() if k not in ("p", "y")}; d["p"] = np.concatenate(out["p"]); d["y"] = np.concatenate(out["y"])
    return d


def interval(diff, games, keep, n=2000, seed=0):
    rng = np.random.default_rng(seed); ug, inv = np.unique(games, return_inverse=True)
    S = np.bincount(inv, weights=diff * keep, minlength=len(ug)); M = np.bincount(inv, weights=keep.astype(float), minlength=len(ug))
    pick = rng.integers(0, len(ug), size=(n, len(ug))); m = S[pick].sum(1) / np.maximum(M[pick].sum(1), 1)
    return np.quantile(m, [0.05, 0.95])


def main(ref, *versions):
    rows, _ = Inputs.read("2025-07-01").walk(); ops = [o for o in C.openings(rows) if o.season == 2025]; del rows
    print(f"openings of 2024-25: {len(ops)}")
    res = {v: detail(C.Chart.load(version_dir(v) / "chart.json"), ops) for v in (ref, *versions)}; b = res[ref]; g = b["game"]
    groups = [("all", np.ones(len(g), bool)), ("a starter missing", b["group"] == 0), ("all there, five changed", b["group"] == 1), ("all there, unchanged", b["group"] == 2)]
    for v, d in res.items():
        print(f"\n== {v}")
        for name, k in groups:
            line = f"  {name:26s} n={k.sum():5d}  loss {d['loss'][k].mean():.4f}  five right {100 * d['exact'][k].mean():5.1f}%"
            if v != ref:
                dl, de = d["loss"] - b["loss"], d["exact"] - b["exact"]; a, e = interval(dl, g, k), interval(de, g, k)
                line += f"  | vs {ref}: loss {dl[k].mean():+.6f} [{a[0]:+.6f}, {a[1]:+.6f}]  five right {100 * de[k].mean():+.4f} [{100 * e[0]:+.4f}, {100 * e[1]:+.4f}]"
            print(line)
        ok = ~np.isnan(d["first"]); print(f"  first choice {100 * d['first'][ok].mean():.1f}% ({int(d['first'][ok].sum())}/{ok.sum()})")
        p, y = d["p"], d["y"]
        for lo, hi in ((0.0, 0.02), (0.02, 0.10), (0.10, 0.30), (0.30, 0.50), (0.50, 0.70), (0.70, 0.90), (0.90, 1.01)):
            k = (p >= lo) & (p < hi); print(f"  chance {lo:.2f}-{hi:.2f}: n={k.sum():6d}  mean {100 * p[k].mean():5.1f}%  started {100 * y[k].mean():5.1f}%")


if __name__ == "__main__":
    main(*sys.argv[1:])

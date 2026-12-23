"""How much better the starting five has become: every stored chart scored on the same openings of 2024-25, who could play counted as
corrected on 21 December 2026 (a DNP for a reason other than the coach's decision is out), each chart with its own numbers.

Per chart: log loss, the most likely five right, the geometric-mean chance of the five that started, by group; against the plain chart
and against the chart before it, the difference with a 90% interval from 2,000 resamples of games (seed 0). Writes versions.pkl to
DEPTH_CHART_SCRATCH (the system's temporary folder without it). Read-only on the hub and the repository; 2024-25 only (the season that
confirms forms). About a minute and 0.9 GB:

    python experiments/score_all_versions.py

Unlike score_versions.py, it counts who could play as corrected, and scores each chart with its own numbers and the terms of the five."""
import os
import pickle
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))         # this repository's package
SCRATCH = Path(os.environ.get("DEPTH_CHART_SCRATCH", tempfile.gettempdir()))
from nba_depth_chart import chart as C  # noqa: E402
from nba_depth_chart.build import Inputs, version_dir  # noqa: E402

VERSIONS = ["2026-12-19_plain", "2026-12-19_replacement", "2026-12-20_depth_edge", "2026-12-20_recent_play", "2026-12-21_depth_edge_availability",
            "2026-12-21_recent_play_availability", "2026-12-22_last_game"]
charts = {v: C.Chart.load(version_dir(v) / "chart.json") for v in VERSIONS}
inputs = Inputs.read("2025-07-01"); res, keys, group = {}, None, None
for numbers in {tuple(sorted((k, str(x)) for k, x in c.constants.items())) for c in charts.values()}:
    use = [v for v, c in charts.items() if tuple(sorted((k, str(x)) for k, x in c.constants.items())) == numbers]; k = charts[use[0]].constants
    rows, _ = inputs.walk(True, k); ops = sorted(C.openings([r for r in rows if r.season == 2025], k), key=lambda o: o.key); del rows
    g = []
    for o in ops:
        prev = o.feats[:, C._F["prev_started"]] > 0; st = o.started.astype(bool)
        g.append(0 if prev.sum() < 5 else (1 if (prev != st).any() else 2))
    if keys is None:
        keys, group = [o.key for o in ops], np.array(g)
    assert keys == [o.key for o in ops] and (group == np.array(g)).all()
    for v in use:
        res[v] = C.score(charts[v], ops); print(v, len(ops), round(float(res[v]["loss"].mean()), 4), flush=True)

games = np.array([k[0] for k in keys]); ug, inv = np.unique(games, return_inverse=True); pick = np.random.default_rng(0).integers(0, len(ug), size=(2000, len(ug)))


def ci(x, keep):
    S = np.bincount(inv, weights=x * keep, minlength=len(ug)); M = np.bincount(inv, weights=keep.astype(float), minlength=len(ug))
    return np.quantile(S[pick].sum(1) / np.maximum(M[pick].sum(1), 1), [0.05, 0.95])


GROUPS = [("all", np.ones(len(keys), bool)), ("a starter of the last game missing", group == 0), ("all five there, five changed", group == 1),
          ("all five there, unchanged", group == 2)]
for v in VERSIONS:
    print(f"\n== {v}")
    for name, k in GROUPS:
        L, E = res[v]["loss"], res[v]["exact"]; line = f"  {name:36s} n={k.sum():5d} loss {L[k].mean():.4f} five right {100 * E[k].mean():5.1f}% chance of the five {100 * np.exp(-L[k].mean()):5.1f}%"
        for ref in ("2026-12-19_plain",) + ((VERSIONS[VERSIONS.index(v) - 1],) if VERSIONS.index(v) > 1 else ()):
            if ref != v:
                d = L - res[ref]["loss"]; e = E - res[ref]["exact"]; a, b = ci(d, k), ci(e, k)
                line += f" | vs {ref}: {d[k].mean():+.4f} [{a[0]:+.4f}, {a[1]:+.4f}], five right {100 * e[k].mean():+.1f} [{100 * b[0]:+.1f}, {100 * b[1]:+.1f}]"
        print(line)
pickle.dump(dict(keys=keys, group=group, scores=res), open(SCRATCH / "versions.pkl", "wb")); print("done")

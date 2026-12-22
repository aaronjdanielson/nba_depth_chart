"""A regular starter's first game back (first_game_back >= 0.5: more than half of the games before the absence started), on the openings
of the fitted seasons (record only) and of 2024-25 (record, and the mean chance each stored chart gave).

Kept as the record behind the confirmation on 2024-25 in docs/method.md and docs/depth_chart.pdf. It is not part of the spoke:
the package does not import it and the nightly update does not run it. It scores the stored charts (artifacts/chart) with the package
as it is: python <this script>"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nba_depth_chart import chart as C
from nba_depth_chart.build import Inputs, version_dir
from nba_depth_chart.replacement import VACANCY
rows, _ = Inputs.read("2025-07-01").walk(); ops = C.openings(rows); del rows; k = VACANCY.index("first_game_back")
charts = {v: C.Chart.load(version_dir(v) / "chart.json") for v in ("2026-12-20_depth_edge", "2026-12-20_recent_play")}
def p_start(chart, o):
    s = o.prior[:, :len(chart.priority)] @ chart.priority + o.vacancy[:, :len(chart.vacancy)] @ chart.vacancy
    if o.opponent_build is not None:
        s = s + C.build(o.roles) @ (chart.opponent * (o.opponent_build - chart.opponent_mean))
    lp, Z = chart.log_probs(s, o.roles, pair=o.pair); return np.exp(lp) @ Z
for label, keep in (("fitted seasons 2018-19 .. 2023-24", lambda s: s <= 2024), ("2024-25", lambda s: s == 2025)):
    y, p = [], {v: [] for v in charts}
    for o in ops:
        if not keep(o.season):
            continue
        j = np.flatnonzero(o.vacancy[:, k] >= 0.5)
        if not len(j):
            continue
        y += o.started[j].astype(float).tolist()
        if o.season == 2025:
            for v, ch in charts.items():
                p[v] += p_start(ch, o)[j].tolist()
    print(label, f"n={len(y)} started {100 * np.mean(y):.1f}%", "  ".join(f"{v}: {100 * np.mean(x):.1f}%" for v, x in p.items() if x), flush=True)

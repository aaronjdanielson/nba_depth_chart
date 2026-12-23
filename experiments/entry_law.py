"""The entry law's forms, chosen on 2023-24, and who it sends in against ESPN's charts of 22 December 2026.

Events as entry.game_events makes them, counted by the walk of the chart 2026-12-22_last_game. Each form is fitted to 2018-19 ..
2022-23 and scored on 2023-24 against the counted graph alone (the fill rates shared out over the bench): fill with a weight fitted,
the five inputs of the graph, and all thirteen. An input left out of a form is set to zero, so its weight stays at zero. Then, before
22 December 2026 (no outcomes): for each of ESPN's starters, who the thirteen-input law sends in with ESPN's five on court and ESPN's
availability, against ESPN's next player at the position. The confirmation on 2024-25, and the version stored, are
scripts/fit_entry.py's. Read-only on the hub and the repository; writes nothing. About a minute and a half:

    python experiments/entry_law.py

First run in a scratch folder on 22 December 2026 with a copy of the walk; this version uses the package's entry.py and gives the same
figures."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))         # this repository's package
from nba_depth_chart import entry as E, hub  # noqa: E402
from nba_depth_chart.build import Inputs, version_dir  # noqa: E402
from nba_depth_chart.chart import Chart  # noqa: E402
from nba_depth_chart.tables import next_rows  # noqa: E402

chart = Chart.load(version_dir("2026-12-22_last_game") / "chart.json"); k = chart.constants
events = Inputs.read("2024-07-01").events(chart.dnp_reason_out, k); tr = [e for e in events if e.season <= 2023]; te = [e for e in events if e.season == 2024]
print(f"events: {len(tr):,} to fit (2018-19 to 2022-23), {len(te):,} to score (2023-24)")


def only(evs, use):
    keep = np.isin(E.NAMES, use)
    return [E.Event(e.game_id, e.team_id, e.season, e.x * keep, e.came_in) for e in evs]


s = E.score(E.counted_law(k), te); print(f"the counted graph: log loss {s['loss'].mean():.4f}, set right {s['right'].mean():.3f}")
law = None
for label, use in (("fill, its weight fitted", ["fill"]), ("the graph", E.LEAVE), ("all thirteen", E.NAMES)):
    law = E.fit(only(tr, use), constants=k); s = E.score(law, only(te, use))
    print(f"{label}: log loss {s['loss'].mean():.4f}, set right {s['right'].mean():.3f}; " + ", ".join(f"{n} {w:+.3f}" for n, w in zip(E.NAMES, law.weights) if n in use))

# before 22 December 2026, no outcomes: ESPN's five on court, ESPN's availability, each starter leaving alone
rows, history = Inputs.read("2026-12-22").walk(chart.dnp_reason_out, k); nxt = next_rows(history, rows); del rows
con = hub.connect("nba"); names = hub.names(); E22 = pd.read_sql("select * from espn_depth_charts_daily where chart_date = '2026-12-22'", con)
POS, out = ["PG", "SG", "SF", "PF", "C"], []
for r in nxt:
    e = E22[E22.team_id == r.team_id]; M = [int(m) for m in r.members]; ix = {m: i for i, m in enumerate(M)}; gone = set(e.player_id[e.injury_status == "Out"])
    depth = {p: [int(q) for q in e[e.position == p].sort_values("depth").player_id if q not in gone] for p in POS}; five: dict = {}
    for p in POS:
        five[p] = next((q for q in depth[p] if q not in five.values()), None)
    if any(q not in ix for q in five.values()):
        continue
    A = np.array([m in set(e.player_id) and m not in gone for m in M]); C5 = [ix[q] for q in five.values()]
    bench = [j for j in np.flatnonzero(A) if j not in C5]; c = E.counted(r.feats, r.roles, r.pairs, k)
    for p in POS:
        i = ix[five[p]]; nxt_p = next((q for q in depth[p] if q not in five.values()), None)
        order = np.array(bench)[np.argsort(-law.chances(c, [i], [q for q in C5 if q != i], bench))]; counted = bench[int(np.argmax(c.leave[i, bench, 0]))]
        out.append(dict(team=r.team_id, pos=p, starter=names.get(five[p]), espn_next=names.get(nxt_p) if nxt_p else None,
                        rank=(int(np.flatnonzero(order == ix[nxt_p])[0]) + 1) if nxt_p in ix and ix[nxt_p] in bench else None, counted=names.get(M[counted])))
T = pd.DataFrame(out); ok = T.espn_next.notna()
print(f"ESPN's next player at the position is the law's first choice for {(T['rank'][ok] == 1).mean():.0%} of {ok.sum()} starters, among its first two for "
      f"{(T['rank'][ok] <= 2).mean():.0%}; the counted graph's first choice for {(T.counted[ok] == T.espn_next[ok]).mean():.0%}")

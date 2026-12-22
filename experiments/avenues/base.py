"""The base of the search of 22 December 2026: the openings of 2018-19 .. 2023-24, with who could play counted by the package's rule of
21 December (dnp_reason_out); the chart of recent play fitted to 2018-19 .. 2022-23 on them (chart.fit); and, for every opening, the log
chance of every five under that chart with what the other scripts need: who started, who started the team's last game and which of them
are missing, the earlier games of the season, and the team's last complete game. Nothing of 2024-25 or later is read.

Writes ops.pkl (the package's openings), chart.pkl (the fitted chart) and base.pkl to DEPTH_CHART_SCRATCH.

Kept as the record behind "Every remaining avenue (22 December 2026)" in docs/method.md. It is not part of the spoke: the package
does not import it and the nightly update does not run it. It was written for the package as it stood during the search, before any
input it tests entered it: commit 539151c with experiments/package_21_december.patch. rounds.sh says how to run it."""
import os
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.environ["DEPTH_CHART_REPO"])
from nba_depth_chart import chart as C  # noqa: E402
from nba_depth_chart.build import Inputs  # noqa: E402

OUT = Path(os.environ["DEPTH_CHART_SCRATCH"]); OUT.mkdir(parents=True, exist_ok=True); F = C._F
rows, _ = Inputs.read("2024-07-01").walk(True); ops = C.openings(rows); (OUT / "ops.pkl").write_bytes(pickle.dumps(ops))
chart = C.fit([o for o in ops if o.season <= 2023]); (OUT / "chart.pkl").write_bytes(pickle.dumps(chart)); print("recent play, fitted:", chart.report, flush=True)
by = {(r.game_id, r.team_id): r for r in rows}; last, prev_game = {}, {}
for r in rows:                                                                                  # the team's previous complete game this season
    k = (r.team_id, r.season); prev_game[(r.game_id, r.team_id)] = last.get(k)
    if r.started is not None and int(r.started.sum()) == 5:
        last[k] = r.game_id
out = []
for o in ops:
    r = by[o.key]; a = np.flatnonzero(r.available); prev_all = r.feats[:, F["prev_started"]] > 0
    s = o.prior @ chart.priority + o.vacancy @ chart.vacancy
    if o.opponent_build is not None:
        s = s + C.build(o.roles) @ (chart.opponent * (o.opponent_build - chart.opponent_mean))
    lp, Z = chart.log_probs(s, o.roles, pair=o.pair)
    out.append(dict(key=o.key, season=o.season, date=o.date, opponent=o.opponent, members=r.members[a], started=o.started.astype(bool), prev=prev_all[a], feats=o.feats, roles=o.roles,
                    vacancy=o.vacancy, lp=lp.astype(np.float32), y=int(np.flatnonzero((Z == o.started).all(1))[0]), past=r.past[:, a], missing=r.members[prev_all & ~r.available],
                    missing_roles=r.roles[prev_all & ~r.available], prev_game=prev_game[o.key]))
(OUT / "base.pkl").write_bytes(pickle.dumps(out)); sel = [o for o in out if o["season"] == 2024]
print(f"2023-24: {len(sel)} openings, log loss {np.mean([-o['lp'][o['y']] for o in sel]):.4f}", flush=True)

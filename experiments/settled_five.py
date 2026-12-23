"""A settled chart: the law of the starting five given who is available, with the team's standing in place of its last game.

The chart in service counts a starter as missing if they started the team's last game, and its player terms include the last game
(who started it, the run, its minutes, margin and second half, returns). Here:
  * the settled five of a game is the five listed players with the highest long start rates (then season start share, then long
    minutes), whether or not they are available; it takes the place of the last game's five wherever the inputs use it (the
    missing starters of the vacancy inputs, the pairs of starters, the height of the last five);
  * S1 keeps only inputs of standing: long start rate and minutes and their shapes, share played, season start share, game score,
    long plus-minus, new team; S2 adds the five-game start rate, minutes and plus-minus;
  * the vacancy inputs about a return (starts_gained_returning, first_game_back) are left out.
Both and the form in service are fitted to 2018-19 .. 2022-23 and scored on 2023-24, as forms are chosen. Nothing of 2024-25 or later
is read for fitting or scoring; the forecasts of 22 December 2026 (no outcomes) are computed for Memphis and against ESPN's charts.
Read-only on the hub and the repository; writes settled_five.pkl to DEPTH_CHART_SCRATCH (the system's temporary folder without it).

    python experiments/settled_five.py

Ran in a scratch folder on 22 December 2026 against this repository's package (commit 4193759), and was moved here with only the
folder it writes to changed: about 17 minutes and 4.4 GB."""
import os
import pickle
import sys
import tempfile
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))         # this repository's package
SCRATCH = Path(os.environ.get("DEPTH_CHART_SCRATCH", tempfile.gettempdir()))
from nba_depth_chart import chart as C  # noqa: E402
from nba_depth_chart import hub  # noqa: E402
from nba_depth_chart.build import Inputs, version_dir  # noqa: E402
from nba_depth_chart.replacement import pair_inputs  # noqa: E402
from nba_depth_chart.tables import next_rows  # noqa: E402

t0 = time.time(); F = C._F
log = lambda *a: print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)  # noqa: E731
k = C.Chart.load(version_dir("2026-12-22_last_game") / "chart.json").constants
STANDING = ["start_long_logit", "minutes_long_48", "played_long", "new_team", "local_rate", "local_rate_x_games", "game_score_short_10", "plus_minus_long_10",
            "new_team_x_minutes_long_48", "start_long_logit_above_-2", "start_long_logit_above_0", "start_long_logit_above_2", "minutes_long_48_above_0.25",
            "minutes_long_48_above_0.5"]
SHORT = ["start_short", "minutes_short_48", "plus_minus_short_10"]
VAC = ["place_open", "fills_missing", "filled_by_missing", "starts_gained_missing", "starts_like_context", "behind_missing"]
assert set(STANDING + SHORT) <= set(C.PRIORITY) and set(VAC) <= set(C.VACANCY)


def settle(r):
    """The row with prev_started replaced by the settled five."""
    f = r.feats.copy(); o = np.lexsort((-f[:, F["minutes_long"]], -f[:, F["local_rate"]], -f[:, F["start_long"]]))
    s = np.zeros(len(f)); s[o[:5]] = 1.0; f[:, F["prev_started"]] = s
    return replace(r, feats=f)


rows, _ = Inputs.read("2024-07-01").walk(True, k); log("walk", len(rows), "rows")
ops = C.openings(rows, k); log("openings, as in service", len(ops))
ops_s = C.openings([settle(r) for r in rows], k); log("openings, settled", len(ops_s))
by = {(r.game_id, r.team_id): r for r in rows}
change = {}
for o in ops:                                                                   # a starter of the last game missing, or a player back
    r = by[o.key]; prev = r.feats[:, F["prev_started"]] > 0
    change[o.key] = bool((prev & ~r.available).any() or (r.feats[:, F["returning"]] * r.available).any())
fits = {}
for name, use, P in (("in service form", None, None), ("S1 standing", "s", STANDING), ("S2 standing + short", "s", STANDING + SHORT)):
    O = ops if use is None else ops_s
    tr = [o for o in O if o.season <= 2023]; te = [o for o in O if o.season == 2024]
    ch = C.fit(tr, constants=k, maxiter=20000) if use is None else C.fit(tr, vacancy=VAC, priority=P, constants=k, maxiter=20000)
    sc = C.score(ch, te); c = np.array([change[o.key] for o in te])
    fits[name] = dict(chart=ch, loss=sc["loss"], exact=sc["exact"], change=c)
    log(f"{name}: 2023-24 log loss {sc['loss'].mean():.4f}, five right {sc['exact'].mean():.3f}; with a change in who can play "
        f"({c.sum()} games) {sc['loss'][c].mean():.4f}, without ({(~c).sum()}) {sc['loss'][~c].mean():.4f}; fit {ch.report}")

# forecasts before 22 December 2026 (no outcomes): Memphis, and the starting fives against ESPN's
rows26, hist26 = Inputs.read("2026-12-22").walk(True, k); nxt = next_rows(hist26, rows26); log("walk to 22 December 2026")
con = hub.connect("nba"); names = hub.names()
E = pd.read_sql("select * from espn_depth_charts_daily where chart_date = '2026-12-22'", con)
POS = ["PG", "SG", "SF", "PF", "C"]


def chances(ch, r, A):
    two = pair_inputs(r.feats, r.roles, r.pairs, k); five = C.five_context(r.feats, r.roles, r.past)
    lp, Z = ch.log_probs(ch.scores(r.feats, r.roles, r.pairs, A, None, r.members, r.past), r.roles, A, two, five)
    o = np.argmax(lp)
    return np.exp(lp) @ Z, Z[o].astype(bool)


out = {}
for name, f in fits.items():
    agree, mem = 0, None
    for r in nxt:
        rr = r if name == "in service form" else settle(r)
        e = E[E.team_id == r.team_id]; M = [int(m) for m in r.members]
        gone = set(e.player_id[e.injury_status == "Out"])
        first = {p: int(e[(e.position == p) & (e.depth == 1)].player_id.iloc[0]) for p in POS}
        five = {p: q for p, q in first.items() if q not in gone}
        for p in POS:
            if p not in five:
                five[p] = next((int(q) for q in e[e.position == p].sort_values("depth").player_id if q not in gone and q not in five.values()), None)
        A = np.array([m in set(e.player_id) and m not in gone for m in M])
        p, top = chances(f["chart"], rr, A); agree += set(np.array(M)[top]) == set(five.values())
        if r.team_id == 1610612763:
            p_all, _ = chances(f["chart"], rr, np.ones(len(M), bool))
            mem = {names.get(m, str(m)): (round(float(a), 3), round(float(b), 3)) for m, a, b in zip(M, p, p_all) if a > 0.02 or b > 0.02}
    out[name] = dict(agree=agree, mem=mem); log(f"{name}: most likely five is ESPN's for {agree} of {len(nxt)} teams")
    log("  Memphis (ESPN's availability, everyone available):", dict(sorted(mem.items(), key=lambda x: -x[1][0])))
pickle.dump(dict(fits={n: {q: v for q, v in f.items()} for n, f in fits.items()}, forecasts=out),
            open(SCRATCH / "settled_five.pkl", "wb"))
log("done")

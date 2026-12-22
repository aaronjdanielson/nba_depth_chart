"""How each player played in the team's last complete game, as inputs beside extras.pkl (who could play corrected).

    gs_last_starter, gs_last_reserve   the last game's game score less what the player's short rate gives for those minutes, / 10,
                                       for those who did and did not start it
    pm_last_starter, pm_last_reserve   the last game's plus-minus, clipped to +-30, / 10

Written to extras_b.pkl: extras.pkl with these four player inputs added at the end.

Kept as the record behind "Every remaining avenue (22 December 2026)" in docs/method.md. It is not part of the spoke: the package
does not import it and the nightly update does not run it. It was written for the package as it stood during the search, before any
input it tests entered it: commit 539151c with experiments/package_21_december.patch. rounds.sh says how to run it."""
import os
import pickle
import sys

import numpy as np

sys.path.insert(0, os.environ["DEPTH_CHART_REPO"])
from nba_depth_chart import chart as C  # noqa: E402
from nba_depth_chart.build import Inputs  # noqa: E402
from nba_depth_chart.games import rosters  # noqa: E402

EXP = os.environ["DEPTH_CHART_SCRATCH"]
base = pickle.loads(open(f"{EXP}/base.pkl", "rb").read()); ex = pickle.loads(open(f"{EXP}/extras.pkl", "rb").read())
assert [o["key"] for o in base] == [e["key"] for e in ex["extras"]]
inp = Inputs.read("2024-07-01"); r = rosters(inp.box, inp.inactives, True); r = r[r.available.astype(bool)]
play = {}
for g, t, p, m, gs, pm in zip(r.game_id, r.team_id, r.player_id, r.minutes, r.game_score, r.plus_minus):
    play.setdefault((g, int(t)), {})[int(p)] = (m, gs, pm)
F = C._F; new = ["gs_last_starter", "gs_last_reserve", "pm_last_starter", "pm_last_reserve"]; seen = 0
for o, e in zip(base, ex["extras"]):
    last = play.get((o["prev_game"], int(o["key"][1])), {}); inc = o["prev"].astype(float); n = len(o["members"])
    gs, pm = np.zeros(n), np.zeros(n)
    for j, p in enumerate(o["members"]):
        v = last.get(int(p))
        if v is None or not np.isfinite(v[0]):
            continue
        m, g, q = (0.0 if not np.isfinite(x) else float(x) for x in v); seen += 1
        gs[j] = (g - o["feats"][j, F["game_score_short"]] / 36 * m) / 10; pm[j] = np.clip(q, -30, 30) / 10
    e["P"] = np.concatenate([e["P"], np.stack([inc * gs, (1 - inc) * gs, inc * pm, (1 - inc) * pm], axis=1).astype(np.float32)], axis=1)
ex["player"] = ex["player"] + new
pickle.dump(ex, open(f"{EXP}/extras_b.pkl", "wb"))
print("openings", len(base), "players with a last game", seen, "inputs", ex["player"])

"""Idea 6 of docs/literature_ideas.md: standing that drifts, and copying recent fives.

The chart in service (M0) with: recent_five, a term of the whole five (its earlier starts this season, the latest counting most);
drift_mean and drift_sd, a player's standing and its uncertainty from a Kalman filter on the logit of his chance to start, whose
uncertainty grows with time away. Forms H1, H2, H3 as in the log, whose rule was written down before scoring.

    python experiments/drift.py choose H1       # fitted to 2018-19 .. 2022-23, scored on 2023-24 (reads only to 1 July 2024)
    python experiments/drift.py rule            # the rule on 2023-24, against M0 of experiments/stacking.py's members
    python experiments/drift.py confirm H2      # the chosen form only: fitted to 2018-19 .. 2023-24, scored on 2024-25

Read-only on the hub and the repository; reads stacking_members.pkl from, and writes to, DEPTH_CHART_SCRATCH."""
import json
import pickle
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from context import C, SCRATCH, against_m0, log  # noqa: E402
from nba_depth_chart.build import Inputs, version_dir  # noqa: E402

RECENT_FADE = 0.7
MU0, VAR0, Q_DAY, Q_SEASON, Q_TEAM = -2.0, 2.0, 0.003, 0.5, 1.0
FORMS = {"H1": (True, False), "H2": (False, True), "H3": (True, True)}       # recent_five, drift_mean and drift_sd
ORDER = ["H1", "H2", "H3"]
DRIFT = ["drift_mean", "drift_sd"]
PRIORITY0, FIVE0, five_inputs0 = list(C.PRIORITY), list(C.FIVE), C.five_inputs


def drift(rows):
    """(game_id, team_id) -> (m, 2) every member's standing and its uncertainty before the game; days, seasons and teams as in
    the log. Rows of one date are all forecast before any of them updates."""
    state, out = {}, {}                                                     # player -> (mu, var, last date, season, team)
    order = sorted(range(len(rows)), key=lambda q: rows[q].date)
    for day in np.split(order, np.flatnonzero(np.diff([rows[q].date.value for q in order])) + 1):
        upd = []
        for q in day:
            r = rows[q]; v = np.zeros((len(r.members), 2))
            for i, p in enumerate(r.members):
                mu, var, last, season, team = state.get(int(p), (MU0, VAR0, r.date, r.season, r.team_id))
                var = var + Q_DAY * max((r.date - last).days, 0) + Q_SEASON * (r.season - season) + Q_TEAM * (team != r.team_id)
                v[i] = mu, np.sqrt(var)
                if r.started is not None and r.available[i]:
                    upd.append((int(p), mu, var, r.date, r.season, r.team_id, float(r.started[i])))
            out[(r.game_id, r.team_id)] = v
        for p, mu, var, d, s, t, y in upd:
            pr = 1.0 / (1.0 + np.exp(-mu)); var = 1.0 / (1.0 / var + pr * (1 - pr)); state[p] = (mu + var * (y - pr), var, d, s, t)
    return out


def recent(r):
    """(five's member indices, ascending) -> the faded count of this season's earlier games it started."""
    out = {}
    if r.past is None or not len(r.past):
        return out
    G = len(r.past)
    for g in np.flatnonzero(r.past[..., 1].sum(1) == 5):
        s = tuple(np.flatnonzero(r.past[g, :, 1]).tolist()); out[s] = out.get(s, 0.0) + RECENT_FADE ** (G - 1 - g)
    return out


@dataclass
class RecentContext(C.FiveContext):
    recent: dict = field(default_factory=dict)

    def within(self, ix):
        base = C.FiveContext.within(self, ix); at = {int(j): q for q, j in enumerate(ix)}
        return RecentContext(base.last_height, base.starts, {tuple(at[j] for j in s): n for s, n in self.recent.items() if all(j in at for j in s)})


def five_inputs(Z, roles, context):
    C.FIVE = FIVE0; out = five_inputs0(Z, roles, context); C.FIVE = FIVE0 + ["recent_five"]
    col = np.zeros((len(Z), 1))
    if isinstance(context, RecentContext):
        rows = C._five_rows(Z.shape[1])
        for s, n in context.recent.items():
            col[rows[s], 0] = n
    return np.concatenate([out, col], axis=1)


def fitted(form, cut, until):
    k = C.Chart.load(version_dir("2026-12-22_last_game") / "chart.json").constants
    rows, _ = Inputs.read(until).walk(True, k); ops = C.openings(rows, k); log("walk and openings", len(ops))
    dr = drift(rows); by = {(r.game_id, r.team_id): r for r in rows}; log("standing walked")
    C.PRIORITY = PRIORITY0 + DRIFT; C.FIVE = FIVE0 + ["recent_five"]; C.five_inputs = five_inputs
    for o in ops:
        r = by[o.key]; o.prior = np.concatenate([o.prior, dr[o.key][r.available]], axis=1)
        base = C.five_context(r.feats, r.roles, r.past)                     # as openings builds it, over the members, then the available
        o.five = RecentContext(base.last_height, base.starts, recent(r)).within(np.flatnonzero(r.available))
    use_five, use_drift = FORMS[form]
    tr = [o for o in ops if o.season <= cut]; te = [o for o in ops if o.season == cut + 1]
    ch = C.fit(tr, priority=PRIORITY0 + (DRIFT if use_drift else []), five=FIVE0 + (["recent_five"] if use_five else []), constants=k, maxiter=20000)
    sc = C.score(ch, te)
    w = dict(recent_five=round(float(ch.five[-1]), 4), drift_mean=round(float(ch.priority[-2]), 4), drift_sd=round(float(ch.priority[-1]), 4))
    out = dict(form=form, cut=cut, keys=[o.key for o in te], loss=sc["loss"], exact=sc["exact"], report=ch.report, weights=w)
    log(form, "fitted to", cut, ch.report, "; next season log loss", round(float(sc["loss"].mean()), 4), w)
    return out


def main():
    cmd = sys.argv[1]
    if cmd == "choose":
        form = sys.argv[2]; res = fitted(form, 2023, "2024-07-01")
        (SCRATCH / f"drift_{form}_2023.pkl").write_bytes(pickle.dumps(res))
    elif cmd == "rule":
        out = {f: against_m0(pickle.loads((SCRATCH / f"drift_{f}_2023.pkl").read_bytes())) for f in ORDER}
        for f in ORDER:
            log("2023-24", json.dumps(out[f]))
        passing = [f for f in ORDER if out[f]["minus_M0"]["interval_90"][1] < 0]
        best = min(passing, key=lambda f: out[f]["minus_M0"]["diff"]) if passing else None
        chosen = next(f for f in ORDER if f in passing and out[f]["minus_M0"]["diff"] <= out[best]["minus_M0"]["diff"] + 0.001) if best else None
        out["rule"] = dict(passing=passing, best=best, chosen=chosen); log(json.dumps(out["rule"]))
        (SCRATCH / "drift_choice.json").write_text(json.dumps(out, indent=1))
    elif cmd == "confirm":
        form = sys.argv[2]; choice = json.loads((SCRATCH / "drift_choice.json").read_text())["rule"]["chosen"]
        assert form == choice, f"only the chosen form ({choice}) is scored on 2024-25"
        res = against_m0(fitted(form, 2024, "2025-07-01")); res["kept"] = res["minus_M0"]["interval_90"][1] < 0
        log("2024-25", json.dumps(res)); (SCRATCH / "drift_confirm.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

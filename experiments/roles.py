"""Idea 5 of docs/literature_ideas.md: the whole five's roles.

The chart in service (M0) with a five's roles from the box score: role_alike, a pair input (how alike two players' rates are),
and role_volume, a term of the whole five (the log-determinant of their likeness). Forms R1, R2, R3 as in the log, whose rule
was written down before scoring.

    python experiments/roles.py choose R1       # fitted to 2018-19 .. 2022-23, scored on 2023-24 (reads only to 1 July 2024)
    python experiments/roles.py rule            # the rule on 2023-24, against M0 of experiments/stacking.py's members
    python experiments/roles.py confirm R2      # the chosen form only: fitted to 2018-19 .. 2023-24, scored on 2024-25

Read-only on the hub and the repository; reads stacking_members.pkl from, and writes to, DEPTH_CHART_SCRATCH."""
import json
import pickle
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from context import C, SCRATCH, against_m0, log  # noqa: E402
from nba_depth_chart import hub  # noqa: E402
from nba_depth_chart.build import Inputs, version_dir  # noqa: E402

STATS = ["FGA", "FTA", "OREB", "DREB", "AST", "STL", "BLK", "TOV", "PF"]
FADE, PRIOR_MIN, RIDGE_DET, FIT_LAST = 0.98, 150.0, 1e-3, 2023
FORMS = {"R1": (True, False), "R2": (False, True), "R3": (True, True)}       # role_alike, role_volume
ORDER = ["R1", "R2", "R3"]
PAIR0, FIVE0, five_inputs0 = list(C.PAIR_HISTORY), list(C.FIVE), C.five_inputs


def role_vectors(until):
    """(game_id, player_id) -> standardized faded rates a minute before the game's date."""
    from nba_depth_chart.games import season_of
    b, _ = hub.roster_rows(until); g = hub.games(until).set_index("game_id").game_date
    b = b.copy(); b["MIN"] = b.MIN.fillna(0.0); b["date"] = b.GAME_ID.map(g); b = b.dropna(subset=["date"]).sort_values("date")
    league = b[STATS].sum().to_numpy() / b.MIN.sum(); S, M = {}, {}; pre = {}
    for _, day in b.groupby("date", sort=True):                     # every listed player gets tonight's vector; those who played update it
        for gid, pid in zip(day.GAME_ID, day.PERSON_ID):
            s, w = S.get(pid, 0.0), M.get(pid, 0.0); pre[(gid, pid)] = (s + PRIOR_MIN * league) / (w + PRIOR_MIN)
        day = day[day.MIN > 0]; x = day[STATS].to_numpy(float); m = day.MIN.to_numpy(float)
        for pid, xi, mi in zip(day.PERSON_ID, x, m):
            S[pid] = FADE * S.get(pid, 0.0) + xi; M[pid] = FADE * M.get(pid, 0.0) + mi
    keys = list(pre); R = np.stack([pre[k] for k in keys]); fit = np.array([season_of(k[0]) <= FIT_LAST for k in keys])
    mu, sd = R[fit].mean(0), R[fit].std(0); Zs = (R - mu) / sd
    log("role vectors", len(keys), "means a minute", np.round(mu, 3).tolist())
    return {k: z for k, z in zip(keys, Zs)}, mu


def alike(z):
    d = ((z[:, None, :] - z[None, :, :]) ** 2).sum(-1)
    return np.exp(-d / (2 * len(STATS)))


@dataclass
class RoleContext(C.FiveContext):
    S: np.ndarray | None = None

    def within(self, ix):
        base = C.FiveContext.within(self, ix)
        return RoleContext(base.last_height, base.starts, None if self.S is None else self.S[np.ix_(ix, ix)])


def five_inputs(Z, roles, context):
    C.FIVE = FIVE0; out = five_inputs0(Z, roles, context); C.FIVE = FIVE0 + ["role_volume"]
    col = np.zeros((len(Z), 1))
    if isinstance(context, RoleContext) and context.S is not None:
        idx = np.argwhere(Z > 0)[:, 1].reshape(len(Z), 5); M = context.S[idx[:, :, None], idx[:, None, :]] + RIDGE_DET * np.eye(5)
        col[:, 0] = np.linalg.slogdet(M)[1]
    return np.concatenate([out, col], axis=1)


def fitted(form, cut, until):
    k = C.Chart.load(version_dir("2026-12-22_last_game") / "chart.json").constants
    rows, _ = Inputs.read(until).walk(True, k); ops = C.openings(rows, k); log("walk and openings", len(ops))
    vec, mu = role_vectors(until); by = {(r.game_id, r.team_id): r for r in rows}; zero = np.zeros(len(STATS)); missing = 0
    C.PAIR_HISTORY = PAIR0 + ["role_alike"]; C.PAIR = C.PAIR_ROLES + C.PAIR_HISTORY; C.FIVE = FIVE0 + ["role_volume"]; C.five_inputs = five_inputs
    for o in ops:
        r = by[o.key]; ids = r.members[r.available]; z = []
        for p in ids:
            v = vec.get((o.key[0], int(p)))
            missing += v is None; z.append(zero if v is None else v)        # no box-score line tonight: the league's rates
        S = alike(np.stack(z)); o.pair = np.concatenate([o.pair, S[..., None]], axis=-1)
        o.five = RoleContext(o.five.last_height, o.five.starts, S)
    log("players without a line, given the league's rates:", missing)
    use_pair, use_five = FORMS[form]
    tr = [o for o in ops if o.season <= cut]; te = [o for o in ops if o.season == cut + 1]
    ch = C.fit(tr, pair=PAIR0 + (["role_alike"] if use_pair else []), five=FIVE0 + (["role_volume"] if use_five else []), constants=k, maxiter=20000)
    sc = C.score(ch, te)
    w = dict(role_alike=round(float(ch.pair[-1]), 4), role_volume=round(float(ch.five[-1]), 4))
    out = dict(form=form, cut=cut, keys=[o.key for o in te], loss=sc["loss"], exact=sc["exact"], report=ch.report, weights=w)
    log(form, "fitted to", cut, ch.report, "; next season log loss", round(float(sc["loss"].mean()), 4), w)
    return out


def main():
    cmd = sys.argv[1]
    if cmd == "choose":
        form = sys.argv[2]; res = fitted(form, 2023, "2024-07-01")
        (SCRATCH / f"roles_{form}_2023.pkl").write_bytes(pickle.dumps(res))
    elif cmd == "rule":
        out = {f: against_m0(pickle.loads((SCRATCH / f"roles_{f}_2023.pkl").read_bytes())) for f in ORDER}
        for f in ORDER:
            log("2023-24", json.dumps(out[f]))
        passing = [f for f in ORDER if out[f]["minus_M0"]["interval_90"][1] < 0]
        best = min(passing, key=lambda f: out[f]["minus_M0"]["diff"]) if passing else None
        chosen = next(f for f in ORDER if f in passing and out[f]["minus_M0"]["diff"] <= out[best]["minus_M0"]["diff"] + 0.001) if best else None
        out["rule"] = dict(passing=passing, best=best, chosen=chosen); log(json.dumps(out["rule"]))
        (SCRATCH / "roles_choice.json").write_text(json.dumps(out, indent=1))
    elif cmd == "confirm":
        form = sys.argv[2]; choice = json.loads((SCRATCH / "roles_choice.json").read_text())["rule"]["chosen"]
        assert form == choice, f"only the chosen form ({choice}) is scored on 2024-25"
        res = against_m0(fitted(form, 2024, "2025-07-01")); res["kept"] = res["minus_M0"]["interval_90"][1] < 0
        log("2024-25", json.dumps(res)); (SCRATCH / "roles_confirm.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

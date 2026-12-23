"""Standing from the team's own games: each player's standing learned from the season's earlier games, given who was available in each.

Stage 1, shared by every team: a law of the five fitted to the training seasons,
  P-a  strength only: long minutes and their shapes, share played, game score, long plus-minus, new team, back from an absence
  P-b  P-a and the long and season start rates (with their shapes)
  P-c  the form in service, the last game included
P-a and P-b have no vacancy inputs and nothing of the last game: the depth edge is one weight for every pair (the two edges summed),
and the five's terms are its make-up and the times it started (no height change from the last five).
Stage 2, the team's own: before game t of a team-season, b (one number per player) maximises

    sum over the season's earlier complete games h of  phi^(t-1-h) log P(S_h | A_h; u_h + Z b)  -  lambda/2 |b|^2,

u_h being stage 1's log P of every five of game h's available players, and tonight's law is P(S | A_t) proportional to
exp(u_t(S) + sum_{i in S} b_i). A bench game is one game among the earlier ones; starts made while a regular was out are explained
by his absence, because A_h is in the law.

Forms are chosen as the repository chooses them: stage 1 fitted to 2018-19 .. 2022-23 and scored on 2023-24, with lambda and phi
chosen there. The chosen form is then confirmed once on 2024-25 (stage 1 fitted to 2018-19 .. 2023-24). Nothing of 2025-26 is
scored. Last, before 22 December 2026 (no outcomes): the standing of Memphis's players, the chances for Memphis, and the most likely
fives against ESPN's. Read-only on the hub and the repository; writes standing.pkl to DEPTH_CHART_SCRATCH (the system's temporary folder without it).

    python experiments/standing.py

Ran in a scratch folder on 23 December 2026 against this repository's package at commit 4193759, and was
moved here with only the folder it writes to changed: about 40 minutes and 4.5 GB."""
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
PA = ["minutes_long_48", "played_long", "returning", "new_team", "game_score_short_10", "plus_minus_long_10", "returning_x_minutes_short_48",
      "new_team_x_minutes_long_48", "minutes_long_48_above_0.25", "minutes_long_48_above_0.5"]
PB = PA + ["start_long_logit", "local_rate", "local_rate_x_games", "returning_x_start_long_logit", "start_long_logit_above_-2", "start_long_logit_above_0",
           "start_long_logit_above_2"]
PAIRS = ["depth_edge_other", "conflict", "lift"]; FIVES = [f for f in C.FIVE if f != "height_change"]
assert set(PB) <= set(C.PRIORITY)
FORMS = {"P-a": dict(vacancy=[], priority=PA, pair=PAIRS, five=FIVES), "P-b": dict(vacancy=[], priority=PB, pair=PAIRS, five=FIVES), "P-c": {}}
LAMBDA, PHI = [0.1, 0.3, 1.0, 3.0], [0.85, 0.95, 1.0]


def merge(pair):
    """The two depth edges summed into the second: one weight whatever the last game was."""
    p = pair.copy(); p[..., 1] += p[..., 0]; p[..., 0] = 0.0
    return p


# one walk to tonight; the seasons to 2024-25 are fitted and scored, 2026-27's games give tonight's standing, 2025-26 is not used
rows, hist = Inputs.read("2026-12-22").walk(True, k); log("walk", len(rows), "rows")
nxt = next_rows(hist, rows); del hist
ids = {(r.game_id, r.team_id): np.asarray(r.members)[r.available].astype(int) for r in rows}
change = {(r.game_id, r.team_id): bool(((r.feats[:, F["prev_started"]] > 0) & ~r.available).any() or (r.feats[:, F["returning"]] * r.available).any())
          for r in rows}
ops = C.openings([r for r in rows if r.season <= 2025], k); ops27 = C.openings([r for r in rows if r.season == 2027], k)
del rows; log("openings", len(ops), "to 2024-25,", len(ops27), "in 2026-27")
merged = {id(o): replace(o, pair=merge(o.pair)) for o in ops + ops27}


def opens(form, O):
    return O if form == "P-c" else [merged[id(o)] for o in O]


def base(ch, O):
    """Per opening: stage 1's log P of every five, the players they are over, and the five that started."""
    out = []
    for o in O:
        s = o.prior[:, :len(ch.priority)] @ ch.priority + o.vacancy[:, :len(ch.vacancy)] @ ch.vacancy
        if o.opponent_build is not None:
            s = s + C.build(o.roles) @ (ch.opponent * (o.opponent_build - ch.opponent_mean))
        lp, Z = ch.log_probs(s, o.roles, pair=o.pair, five=o.five); ix = np.flatnonzero(Z.any(0))
        out.append((lp, ix, int(np.flatnonzero((Z == o.started).all(1))[0])))
    return out


def fgh(b, games, w, lam, hess=True):
    f, g = 0.5 * lam * b @ b, lam * b; H = lam * np.eye(len(b)) if hess else None
    for (pidx, Z, lp, y), wh in zip(games, w):
        v = lp + Z @ b[pidx]; m = v.max(); e = np.exp(v - m); s = e.sum(); f += wh * (m + np.log(s) - v[y])
        if hess:
            p = e / s; q = p @ Z; g[pidx] += wh * (q - Z[y]); H[np.ix_(pidx, pidx)] += wh * (Z.T @ (p[:, None] * Z) - np.outer(q, q))
    return f, g, H


def newton(b, games, w, lam, iters=40):
    for _ in range(iters):
        f, g, H = fgh(b, games, w, lam); step = np.linalg.solve(H, g); dec = float(g @ step)
        if dec < 1e-10:
            break
        t = 1.0
        while t > 1e-4 and fgh(b - t * step, games, w, lam, hess=False)[0] > f - 0.25 * t * dec:
            t *= 0.5
        b = b - t * step
    return b


def standing(B, O, lam, phi, keep=None):
    """Per opening of O: log loss and whether the most likely five is right, b fitted to the team-season's earlier openings."""
    by: dict = {}
    for q, o in enumerate(O):
        by.setdefault((o.key[1], o.season), []).append(q)
    loss, right = np.zeros(len(O)), np.zeros(len(O), bool)
    for (team, season), qs in by.items():
        qs = sorted(qs, key=lambda q: O[q].date); players = sorted({int(p) for q in qs for p in ids[O[q].key]}); at = {p: i for i, p in enumerate(players)}
        b, games = np.zeros(len(players)), []
        for q in qs:
            lp, ix, y = B[q]; pidx = np.array([at[int(p)] for p in ids[O[q].key][ix]]); Z = C.fives(len(ix))
            if games:
                b = newton(b, games, phi ** np.arange(len(games) - 1, -1, -1.0), lam)
            v = lp + Z @ b[pidx]; v = v - np.logaddexp.reduce(v); loss[q] = -v[y]; right[q] = int(np.argmax(v)) == y
            games.append((pidx, Z, lp, y))
        if keep is not None:
            b = newton(b, games, phi ** np.arange(len(games) - 1, -1, -1.0), lam); keep[team] = (dict(zip(players, b)), games)
    return loss, right


def interval(d, groups=None, n=2000, seed=0):
    """(mean, 5%, 95%) of d by a bootstrap over openings, or over the groups given."""
    rng = np.random.default_rng(seed); d = np.asarray(d, float)
    if groups is None:
        m = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)])
    else:
        g = pd.factorize(pd.Series(list(groups)))[0]; G = g.max() + 1; S, N = np.bincount(g, d, G), np.bincount(g, None, G)
        m = np.array([(lambda i: S[i].sum() / N[i].sum())(rng.integers(0, G, G)) for _ in range(n)])
    return float(d.mean()), float(np.quantile(m, 0.05)), float(np.quantile(m, 0.95))


def stage1(form, train):
    return C.fit(opens(form, train), constants=k, maxiter=20000, **FORMS[form])


res = dict(forms=FORMS, grid=dict(lam=LAMBDA, phi=PHI))
# selection: stage 1 to 2022-23, scored on 2023-24
tr = [o for o in ops if o.season <= 2023]; te = [o for o in ops if o.season == 2024]; ch24 = np.array([change[o.key] for o in te])
sel = {}
for form in FORMS:
    ch = stage1(form, tr); B = base(ch, opens(form, te)); l1 = np.array([-lp[y] for lp, _, y in B]); r1 = np.array([int(np.argmax(lp)) == y for lp, _, y in B])
    sel[(form, None, None)] = (l1, r1); log(f"{form} stage 1 alone: 2023-24 log loss {l1.mean():.4f}, five right {r1.mean():.3f}; fit {ch.report}")
    for lam in LAMBDA:
        for phi in PHI:
            loss, right = standing(B, opens(form, te), lam, phi); sel[(form, lam, phi)] = (loss, right)
            log(f"  {form} lambda {lam} phi {phi}: log loss {loss.mean():.4f}, five right {right.mean():.3f}; changed availability {loss[ch24].mean():.4f}, "
                f"unchanged {loss[~ch24].mean():.4f}")
    del ch, B
res["selection"] = dict(keys=[o.key for o in te], change=ch24, results=sel)
base_l = sel[("P-c", None, None)][0]; best = min((key for key in sel if key[1] is not None), key=lambda key: sel[key][0].mean())
log(f"chosen on 2023-24: {best}, log loss {sel[best][0].mean():.4f} against the form in service {base_l.mean():.4f}")
groups = [(o.key[1], o.season) for o in te]
for key in sorted({best} | {(f, *min(((lam, phi) for lam in LAMBDA for phi in PHI), key=lambda q: sel[(f, *q)][0].mean())) for f in FORMS}, key=str):
    d = sel[key][0] - base_l
    log(f"  {key} less the form in service: by team-game {interval(d)}, by team-season {interval(d, groups)}")
pickle.dump(res, open(SCRATCH / "standing.pkl", "wb"))

# confirmation, once, of the form chosen: stage 1 to 2023-24, scored on 2024-25
form, lam, phi = best
tr = [o for o in ops if o.season <= 2024]; te = [o for o in ops if o.season == 2025]; ch25 = np.array([change[o.key] for o in te]); groups = [(o.key[1], o.season) for o in te]
ref = stage1("P-c", tr); Br = base(ref, te); lr = np.array([-lp[y] for lp, _, y in Br]); rr = np.array([int(np.argmax(lp)) == y for lp, _, y in Br]); del Br
log(f"2024-25, the form in service: log loss {lr.mean():.4f}, five right {rr.mean():.3f}")
chs = ref if form == "P-c" else stage1(form, tr); B = base(chs, opens(form, te)); loss, right = standing(B, opens(form, te), lam, phi); del B
d = loss - lr
log(f"2024-25, {best}: log loss {loss.mean():.4f}, five right {right.mean():.3f}; changed availability {loss[ch25].mean():.4f} against {lr[ch25].mean():.4f}, "
    f"unchanged {loss[~ch25].mean():.4f} against {lr[~ch25].mean():.4f}")
log(f"  less the form in service: by team-game {interval(d)}, by team-season {interval(d, groups)}; five right {right.mean() - rr.mean():+.3f}")
res["confirmation"] = dict(keys=[o.key for o in te], change=ch25, chosen=best, loss=loss, right=right, service_loss=lr, service_right=rr, report=chs.report)
pickle.dump(res, open(SCRATCH / "standing.pkl", "wb"))
del ops

# before 22 December 2026, no outcomes: standing from 2026-27's games so far, with stage 1 as fitted to 2023-24
O27 = opens(form, ops27); keep: dict = {}; standing(base(chs, O27), O27, lam, phi, keep=keep)
con = hub.connect("nba"); names = hub.names()
E = pd.read_sql("select * from espn_depth_charts_daily where chart_date = '2026-12-22'", con); POS = ["PG", "SG", "SF", "PF", "C"]


def chances(r, A):
    two = pair_inputs(r.feats, r.roles, r.pairs, k); two = two if form == "P-c" else merge(two); five = C.five_context(r.feats, r.roles, r.past)
    lp, Z = chs.log_probs(chs.scores(r.feats, r.roles, r.pairs, A, None, r.members, r.past), r.roles, A, two, five)
    bt = keep.get(r.team_id, ({}, None))[0]; v = lp + Z @ np.array([bt.get(int(m), 0.0) for m in r.members]); v = v - np.logaddexp.reduce(v)
    return np.exp(v) @ Z, Z[int(np.argmax(v))].astype(bool)


agree, fc = 0, {}
for r in nxt:
    e = E[E.team_id == r.team_id]; M = [int(m) for m in r.members]; gone = set(e.player_id[e.injury_status == "Out"])
    first = {p: int(e[(e.position == p) & (e.depth == 1)].player_id.iloc[0]) for p in POS}; five = {p: q for p, q in first.items() if q not in gone}
    for p in POS:
        if p not in five:
            five[p] = next((int(q) for q in e[e.position == p].sort_values("depth").player_id if q not in gone and q not in five.values()), None)
    A = np.array([m in set(e.player_id) and m not in gone for m in M]); p, top = chances(r, A); p_all, _ = chances(r, np.ones(len(M), bool))
    agree += set(np.array(M)[top]) == set(five.values()); fc[r.team_id] = dict(members=M, p=p, p_all=p_all, top=top, espn=set(five.values()))
    if r.team_id == 1610612763:
        bt = keep.get(r.team_id, ({}, None))[0]
        log("Memphis (ESPN's availability, everyone available, b):", {names.get(m, str(m)): (round(float(a), 3), round(float(c), 3), round(bt.get(m, 0.0), 2))
                                                                      for m, a, c in sorted(zip(M, p, p_all), key=lambda x: -x[1]) if a > 0.02 or c > 0.02})
log(f"the most likely five is ESPN's for {agree} of {len(nxt)} teams")
res["forecast"] = dict(agree=agree, teams=fc, b={t: v[0] for t, v in keep.items()})
pickle.dump(res, open(SCRATCH / "standing.pkl", "wb")); log("done")

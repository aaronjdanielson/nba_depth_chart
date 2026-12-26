"""Blend chart versions (stacking): docs/literature_ideas.md, idea 2. The rule is written there.

Members, as in experiments/settled_five.py: M0 (the form in service), S1 (standing, the settled five), S2 (S1 with recent play).
Each is fitted to the seasons up to a cut and gives, for each opening of the next season, its log chance of every five of the
available players. Cuts: 2021-22 (scores 2022-23, where the blend weights for 2023-24 are fitted), 2022-23 (scores 2023-24: the
choice of form, and the blend weights for 2024-25), 2023-24 (scores 2024-25: the confirmation).

    python experiments/stacking.py members      (the walk to 2024-25 and nine fits; writes stacking_members.pkl)
    python experiments/stacking.py blend        (the forms, the rule; writes stacking.json)

Read-only on the hub and the repository; writes to DEPTH_CHART_SCRATCH (the system's temporary folder without it)."""
import json
import os
import pickle
import sys
import tempfile
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
SCRATCH = Path(os.environ.get("DEPTH_CHART_SCRATCH", tempfile.gettempdir()))
from nba_depth_chart import chart as C  # noqa: E402
from nba_depth_chart.build import Inputs, version_dir  # noqa: E402

t0 = time.time(); F = C._F
log = lambda *a: print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)  # noqa: E731
STANDING = ["start_long_logit", "minutes_long_48", "played_long", "new_team", "local_rate", "local_rate_x_games", "game_score_short_10", "plus_minus_long_10",
            "new_team_x_minutes_long_48", "start_long_logit_above_-2", "start_long_logit_above_0", "start_long_logit_above_2", "minutes_long_48_above_0.25",
            "minutes_long_48_above_0.5"]
SHORT = ["start_short", "minutes_short_48", "plus_minus_short_10"]
VAC = ["place_open", "fills_missing", "filled_by_missing", "starts_gained_missing", "starts_like_context", "behind_missing"]
CUTS = (2022, 2023, 2024)                       # last season fitted (2021-22, 2022-23, 2023-24); the season scored is the next
MEMBERS = ("M0", "S1", "S2")
FORMS = ("T", "L1", "L", "LC", "G")             # simplest first


def settle(r):
    """As experiments/settled_five.py: prev_started replaced by the five listed players with the highest long start rates."""
    f = r.feats.copy(); o = np.lexsort((-f[:, F["minutes_long"]], -f[:, F["local_rate"]], -f[:, F["start_long"]]))
    s = np.zeros(len(f)); s[o[:5]] = 1.0; f[:, F["prev_started"]] = s
    return replace(r, feats=f)


def full(chart, o):
    """The log chance of every five of the opening's available players, and the place of the five that started (as chart.score)."""
    s = o.prior[:, :len(chart.priority)] @ chart.priority + o.vacancy[:, :len(chart.vacancy)] @ chart.vacancy
    if o.opponent_build is not None:
        s = s + C.build(o.roles) @ (chart.opponent * (o.opponent_build - chart.opponent_mean))
    lp, Z = chart.log_probs(s, o.roles, pair=o.pair, five=o.five)
    return lp.astype(np.float64), int(np.flatnonzero((Z == o.started).all(1))[0])


def members() -> None:
    k = C.Chart.load(version_dir("2026-12-22_last_game") / "chart.json").constants
    rows, _ = Inputs.read("2025-07-01").walk(True, k); log("walk", len(rows), "rows")
    ops = C.openings(rows, k); ops_s = C.openings([settle(r) for r in rows], k); log("openings", len(ops), len(ops_s))
    assert [o.key for o in ops] == [o.key for o in ops_s]
    by = {(r.game_id, r.team_id): r for r in rows}; changed = []
    for o in ops:
        r = by[o.key]; prev = r.feats[:, F["prev_started"]] > 0
        changed.append(bool((prev & ~r.available).any() or (r.feats[:, F["returning"]] * r.available).any()))
    out = dict(keys=[o.key for o in ops], season=np.array([o.season for o in ops]), changed=np.array(changed), lp={}, y={}, report={})
    for cut in CUTS:
        for m in MEMBERS:
            O = ops if m == "M0" else ops_s; tr = [o for o in O if o.season <= cut]; te = [(q, o) for q, o in enumerate(O) if o.season == cut + 1]
            ch = C.fit(tr, constants=k, maxiter=20000) if m == "M0" else C.fit(tr, vacancy=VAC, priority=STANDING + (SHORT if m == "S2" else []), constants=k, maxiter=20000)
            res = [full(ch, o) for _, o in te]; out["lp"][(m, cut)] = [x[0] for x in res]; out["y"][(m, cut)] = np.array([x[1] for x in res])
            out["report"][(m, cut)] = ch.report; out.setdefault("places", {})[cut] = np.array([q for q, _ in te])
            log(f"{m} fitted to {cut}: {ch.report}; next season log loss {np.mean([-a[b] for a, b in res]):.4f}")
    (SCRATCH / "stacking_members.pkl").write_bytes(pickle.dumps(out)); log("done")


def blend_lp(form, theta, lps, ch):
    """The blend's log chance of every five, per opening: lps[m][i] for member m, ch[i] whether who can play changed."""
    from scipy.special import logsumexp, softmax
    out = []
    for i in range(len(lps[0])):
        if form == "T":
            u = theta[0] * lps[0][i]
        elif form == "G":
            u = sum(a * l[i] for a, l in zip(theta, lps))
        else:
            w = softmax(theta[:len(lps)] if form != "LC" or not ch[i] else theta[len(lps):])
            u = logsumexp(np.stack([l[i] for l in lps]), axis=0, b=w[:, None])
        out.append(u - logsumexp(u))
    return out


def form_members(form):
    return {"T": [0], "L1": [0, 1], "L": [0, 1, 2], "LC": [0, 1, 2], "G": [0, 1, 2]}[form]


def fit_form(form, lps, ys, ch):
    from scipy.optimize import minimize
    n = len(lps); x0 = {"T": np.ones(1), "G": np.r_[1.0, np.zeros(n - 1)], "LC": np.r_[2.0, np.zeros(n - 1), 2.0, np.zeros(n - 1)]}.get(form, np.r_[2.0, np.zeros(n - 1)])

    def f(th):
        return -float(np.mean([l[y] for l, y in zip(blend_lp(form, th, lps, ch), ys)]))
    bounds = [(0, None)] * len(x0) if form in ("T", "G") else None
    return minimize(f, x0, method="L-BFGS-B", bounds=bounds).x


def interval(d, games, n=2000, seed=0):
    at = {g: q for q, g in enumerate(dict.fromkeys(games))}; g = np.array([at[x] for x in games]); S, N = np.bincount(g, d), np.bincount(g)
    rng = np.random.default_rng(seed); ms = [S[i].sum() / N[i].sum() for i in (rng.integers(0, len(S), len(S)) for _ in range(n))]
    return [round(float(np.quantile(ms, 0.05)), 4), round(float(np.quantile(ms, 0.95)), 4)]


def score_forms(d, forms, fit_cut, score_cut) -> dict:
    """Each form's blend weights fitted on the season after fit_cut, scored on the season after score_cut, against M0."""
    ch_fit = d["changed"][d["places"][fit_cut]]; ch = d["changed"][d["places"][score_cut]]
    games = [d["keys"][q][0] for q in d["places"][score_cut]]; y = d["y"][("M0", score_cut)]
    assert all((d["y"][(m, c)] == d["y"][("M0", c)]).all() for m in MEMBERS for c in (fit_cut, score_cut))
    base = np.array([-l[t] for l, t in zip(d["lp"][("M0", score_cut)], y)]); res = {}
    for m in MEMBERS:
        res[m] = dict(log_loss=round(float(np.mean([-l[t] for l, t in zip(d["lp"][(m, score_cut)], y)])), 4))
    res["M0"]["five_right"] = round(float(np.mean([int(np.argmax(l)) == t for l, t in zip(d["lp"][("M0", score_cut)], y)])), 4)

    def sub(diff, m):
        return dict(n=int(m.sum()), diff=round(float(diff[m].mean()), 4), interval_90=interval(diff[m], [g for g, c in zip(games, m) if c]))
    for form in forms:
        ms = [MEMBERS[i] for i in form_members(form)]
        th = fit_form(form, [d["lp"][(m, fit_cut)] for m in ms], d["y"][("M0", fit_cut)], ch_fit)
        lp = blend_lp(form, th, [d["lp"][(m, score_cut)] for m in ms], ch); loss = np.array([-l[t] for l, t in zip(lp, y)]); diff = loss - base
        res[form] = dict(theta=np.round(th, 4).tolist(), log_loss=round(float(loss.mean()), 4),
                         five_right=round(float(np.mean([int(np.argmax(l)) == t for l, t in zip(lp, y)])), 4),
                         minus_M0=sub(diff, np.ones(len(diff), bool)), changed=sub(diff, ch), unchanged=sub(diff, ~ch))
        log(score_cut + 1, form, json.dumps(res[form]))
    return res


def blend() -> None:
    """Every form on 2023-24, the rule, then the chosen form alone on 2024-25."""
    d = pickle.loads((SCRATCH / "stacking_members.pkl").read_bytes())
    s = score_forms(d, FORMS, 2022, 2023); passing = [f for f in FORMS if s[f]["minus_M0"]["interval_90"][1] < 0]
    best = min(passing, key=lambda f: s[f]["log_loss"]) if passing else None
    chosen = next(f for f in FORMS if f in passing and s[f]["log_loss"] <= s[best]["log_loss"] + 0.001) if best else None
    out = {"2023-24": s}
    if chosen:
        out["2024-25"] = score_forms(d, [chosen], 2023, 2024)
    kept = None if chosen is None else out["2024-25"][chosen]["minus_M0"]["interval_90"][1] < 0
    out["rule"] = dict(passing=passing, best=best, chosen=chosen, kept_on_2024_25=kept)
    (SCRATCH / "stacking.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out["rule"]))


if __name__ == "__main__":
    {"members": members, "blend": blend}[sys.argv[1]]()

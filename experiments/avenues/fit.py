"""Fit and score a form of the chart with extra inputs, every weight fitted together as chart.fit does.

    fit.py <name> <input> [<input> ...]

Fits to 2018-19 .. 2022-23, scores 2023-24 and writes <name>.pkl to DEPTH_CHART_SCRATCH. An input is a player input of an extras file
(extras.pkl), a derived player input (DERIVED: shapes and interactions of the chart's own inputs, splits of the extras), a five input
of the extras file, or a derived five input (DERIVED5: how many starters change, the make-up classes). EXTRAS names another extras
file; WARM=<name> starts from that form's weights; MAXITER, RIDGE and DECAY change the solver's steps, the ridge and the weight of
older seasons; SAVE_LP=1 also writes every five's log chance (<name>_lp.pkl, for changes.py and enters.py). tune.py and confirm.py
import it.

Kept as the record behind "Every remaining avenue (22 December 2026)" in docs/method.md. It is not part of the spoke: the package
does not import it and the nightly update does not run it. It was written for the package as it stood during the search, before any
input it tests entered it: commit 539151c with experiments/package_21_december.patch. rounds.sh says how to run it."""
import os
import pickle
import sys
import time

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, os.environ["DEPTH_CHART_REPO"])
from nba_depth_chart import chart as C  # noqa: E402

EXP = R1 = os.environ["DEPTH_CHART_SCRATCH"]
pr = {p: k for k, p in enumerate(C.PRIORITY)}; va = {v: k for k, v in enumerate(C.VACANCY)}
P = lambda o, n: o.prior[:, pr[n]]                                                                                              # noqa: E731
hinge = lambda x, k: np.maximum(x - k, 0.0)                                                                                     # noqa: E731


def derived(xp):
    X_ = lambda e, n: e["P"][:, xp[n]].astype(np.float64)                                                                       # noqa: E731
    d = {
        # splits of the extras by whether a starter is missing (place_open: j did not start the last game and a starter is missing)
        "promoted_half_open": lambda o, e: X_(e, "promoted_half") * o.vacancy[:, va["place_open"]],
        "minutes_reserve_open": lambda o, e: X_(e, "minutes_reserve") * o.vacancy[:, va["place_open"]],
        # shapes of the priority inputs
        "start_long_sq": lambda o, e: P(o, "start_long_logit") ** 2 / 10, "start_short_sq": lambda o, e: (P(o, "start_short") - 0.5) ** 2,
        "minutes_long_sq": lambda o, e: (P(o, "minutes_long_48") - 0.4) ** 2 * 4, "minutes_short_sq": lambda o, e: (P(o, "minutes_short_48") - 0.4) ** 2 * 4,
        # interactions with the last game's start, a return and a new team
        "prev_x_start_short": lambda o, e: P(o, "prev_started") * P(o, "start_short"), "prev_x_minutes_short": lambda o, e: P(o, "prev_started") * P(o, "minutes_short_48"),
        "prev_x_start_long": lambda o, e: P(o, "prev_started") * P(o, "start_long_logit"), "prev_x_local_rate": lambda o, e: P(o, "prev_started") * P(o, "local_rate"),
        "returning_x_start_long": lambda o, e: P(o, "returning") * P(o, "start_long_logit"), "returning_x_minutes_short": lambda o, e: P(o, "returning") * P(o, "minutes_short_48"),
        "returning_x_start_short": lambda o, e: P(o, "returning") * P(o, "start_short"), "returning_x_local_rate": lambda o, e: P(o, "returning") * P(o, "local_rate"),
        "returning_x_minutes_long": lambda o, e: P(o, "returning") * P(o, "minutes_long_48"),
        "new_team_x_minutes_long": lambda o, e: P(o, "new_team") * P(o, "minutes_long_48"), "new_team_x_start_long": lambda o, e: P(o, "new_team") * P(o, "start_long_logit"),
        "new_team_x_minutes_short": lambda o, e: P(o, "new_team") * P(o, "minutes_short_48"), "new_team_x_start_short": lambda o, e: P(o, "new_team") * P(o, "start_short"),
    }
    for knot in (-2, 0, 2):                                                                     # bends: max(0, x - knot)
        d[f"start_long_h{knot}"] = lambda o, e, k=knot: hinge(P(o, "start_long_logit"), k)
    for knot in (0.25, 0.5):
        d[f"minutes_long_h{knot}"] = lambda o, e, k=knot: hinge(P(o, "minutes_long_48"), k)
        d[f"minutes_short_h{knot}"] = lambda o, e, k=knot: hinge(P(o, "minutes_short_48"), k)
    for knot in (0.3, 0.7):
        d[f"start_short_h{knot}"] = lambda o, e, k=knot: hinge(P(o, "start_short"), k)
        d[f"local_rate_h{knot}"] = lambda o, e, k=knot: hinge(P(o, "local_rate"), k)
    return d


def kept(o, Z):
    return Z @ P(o, "prev_started")


DERIVED5 = {
    "kept_pairs": lambda o, Z: (lambda k: k * (k - 1) / 2)(kept(o, Z)),                         # pairs of the five who both started the last game
    "keep_all": lambda o, Z: (kept(o, Z) == P(o, "prev_started").sum()).astype(float),          # keeps every last-game starter who can play
    "changes_2plus": lambda o, Z: (P(o, "prev_started").sum() - kept(o, Z) >= 2).astype(float), # the coach changes two or more of them
    "kept_pairs_missing": lambda o, Z: (lambda k: k * (k - 1) / 2)(kept(o, Z)) * float(P(o, "prev_started").sum() < 5),
}


COMP = [(3, 1), (2, 2), (3, 2), (4, 1), (2, 0), (3, 0), (1, 1), (1, 2), (4, 0), (2, 3)]       # (guards, bigs) of a five; (2, 1) is the base


def comp(o, Z):
    b = np.rint(Z @ C.build(o.roles)[:, :2]).astype(int); return b[:, 0], b[:, 1]


for _g, _b in COMP:
    DERIVED5[f"comp_g{_g}_b{_b}"] = lambda o, Z, g=_g, bb=_b: ((comp(o, Z)[0] == g) & (comp(o, Z)[1] == bb)).astype(float)
DERIVED5["comp_rare"] = lambda o, Z: (lambda g, b: (~np.isin(g * 10 + b, [21] + [x * 10 + y for x, y in COMP])).astype(float))(*comp(o, Z))


def run(name, want, ops, extras, w0=None, out_dir=R1, maxiter=None, quiet=False, ridge=None, season_decay=None, fit_through=2023, test_season=2024):
    """Fit ``want`` beside the recent-play form to the openings of 2018-19 .. 2022-23, score 2023-24, write <out_dir>/<name>.pkl.
    ``w0``: starting weights, an array in this form's order or a dict by name (names missing start at zero). ``season_decay``: an
    opening of season s counts decay ** (2023 - s) in the fit."""
    t0 = time.time(); assert [o.key for o in ops] == [e["key"] for e in extras["extras"]]
    xp = {p: k for k, p in enumerate(extras["player"])}; D = derived(xp); X_ = lambda e, n: e["P"][:, xp[n]].astype(np.float64)   # noqa: E731
    pn = [w for w in want if w in xp or w in D]; fi = [extras["five"].index(w) for w in want if w in extras["five"]]
    f5 = [w for w in want if w in DERIVED5]
    assert len(pn) + len(fi) + len(f5) == len(want), want

    def pcols(o, e):
        return np.stack([X_(e, n) if n in xp else D[n](o, e) for n in pn], axis=1) if pn else np.zeros((len(o.started), 0))

    def groups(items, mean):
        by_n, out = {}, []
        for o, e in items:
            by_n.setdefault(len(o.started), []).append((o, e))
        for n, its in sorted(by_n.items()):
            Z = C.fives(n); os_ = [o for o, _ in its]; R = np.stack([o.roles for o in os_])
            opp = np.stack([np.zeros(3) if o.opponent_build is None else o.opponent_build - mean for o in os_])
            X = np.concatenate([np.stack([o.prior for o in os_]), np.stack([o.vacancy for o in os_]), np.stack([C.build(o.roles) for o in os_]) * opp[:, None, :],
                                np.stack([pcols(o, e) for o, e in its])], axis=-1)
            y = np.array([np.flatnonzero((Z == o.started).all(1))[0] for o in os_])
            Cm = np.concatenate([np.concatenate([C.competition(Z, R[a:a + 256]).astype(np.float32) for a in range(0, len(os_), 256)]),
                                 np.stack([C.pair_sums(o.pair) for o in os_]).astype(np.float32), np.stack([e["G"][:, fi] for _, e in its]),
                                 np.stack([np.stack([DERIVED5[f](o, Z) for f in f5], axis=1) if f5 else np.zeros((len(Z), 0)) for o in os_]).astype(np.float32)], axis=-1)
            out.append((Z, X, Cm, y, [o.key for o in os_]))
        return out

    pairs = list(zip(ops, extras["extras"])); fit = [(o, e) for o, e in pairs if o.season <= fit_through]; test = [(o, e) for o, e in pairs if o.season == test_season]
    mean = np.mean([o.own_build for o, _ in fit], axis=0); G = groups(fit, mean); d = G[0][1].shape[-1]; ridge = C.RIDGE if ridge is None else ridge
    sw = {k: (1.0 if season_decay is None else season_decay ** (fit_through - o.season)) for o, _ in fit for k in [o.key]}
    WT = [np.array([sw[k] for k in g[4]]) for g in G]; N = float(sum(w.sum() for w in WT))

    def objective(w):
        tot, grad = 0.5 * ridge * w @ w, ridge * w
        for (Z, X, Cm, y, _), wt in zip(G, WT):
            for a in range(0, len(y), 512):
                x, c, t, q = X[a:a + 512], Cm[a:a + 512], y[a:a + 512], wt[a:a + 512]; i = np.arange(len(t))
                u = (x @ w[:d]) @ Z.T + c @ w[d:]; top = u.max(1, keepdims=True); e = np.exp(u - top); s = e.sum(1, keepdims=True)
                tot += float(q @ (top[:, 0] + np.log(s[:, 0]) - u[i, t])); r = e / s; r[i, t] -= 1.0; r *= q[:, None]
                grad[:d] += np.einsum("bn,bnd->d", r @ Z, x); grad[d:] += np.einsum("bc,bck->k", r, c)
        return tot / N, grad / N

    k = G[0][2].shape[-1]; opts = dict(C.SOLVER_OPTIONS)
    names = C.PRIORITY + C.VACANCY + C.OPPONENT + pn + C.PAIR + [extras["five"][j] for j in fi] + f5
    if isinstance(w0, dict):
        w0 = np.array([w0.get(n, 0.0) for n in names])
    if maxiter:
        opts["maxiter"] = maxiter
    res = minimize(objective, np.zeros(d + k) if w0 is None else np.asarray(w0, float), jac=True, method=C.SOLVER, options=opts); w = res.x
    del G; T = groups(test, mean); loss, right, keys, lps = [], [], [], {}
    for Z, X, Cm, y, idx in T:
        u = (X @ w[:d]) @ Z.T + Cm @ w[d:]; lse = np.logaddexp.reduce(u, axis=1); i = np.arange(len(y))
        loss += list(lse - u[i, y]); right += list((u.argmax(1) == y).astype(float)); keys += idx
        if os.environ.get("SAVE_LP"):                                                           # every five's log chance, for changes.py
            lps.update({key: (u[j] - lse[j]).astype(np.float32) for j, key in enumerate(idx)})
    if lps:
        pickle.dump(lps, open(f"{out_dir}/{name}_lp.pkl", "wb"))
    loss, right = np.array(loss), np.array(right)
    out = dict(name=name, want=want, w=w, names=names, keys=keys, loss=loss, right=right, fit_loss=float(res.fun), converged=bool(res.success), nit=int(res.nit))
    pickle.dump(out, open(f"{out_dir}/{name}.pkl", "wb"))
    if not quiet:
        print(f"{name}: 2023-24 loss {loss.mean():.6f}, five right {100 * right.mean():.2f}%, penalised fit loss {res.fun:.7f}, converged {res.success} ({res.nit} steps), "
              f"{time.time() - t0:.0f}s; " + ", ".join(f"{n} {v:+.3f}" for n, v in zip(names, w) if n in want), flush=True)
    return out


def load(ops=f"{EXP}/ops.pkl", extras=f"{R1}/extras.pkl"):
    return pickle.loads(open(ops, "rb").read()), pickle.loads(open(extras, "rb").read())


if __name__ == "__main__":
    ops, ex = load(extras=os.environ.get("EXTRAS", f"{R1}/extras.pkl")); w0 = None
    if os.environ.get("WARM"):                                                                  # start from another form's weights, by name
        b = pickle.loads(open(f"{R1}/{os.environ['WARM']}.pkl", "rb").read()); w0 = dict(zip(b["names"], b["w"]))
    run(sys.argv[1], sys.argv[2:], ops, ex, w0=w0, maxiter=int(os.environ.get("MAXITER", 0)) or None, ridge=float(os.environ["RIDGE"]) if os.environ.get("RIDGE") else None,
        season_decay=float(os.environ["DECAY"]) if os.environ.get("DECAY") else None)

#!/usr/bin/env python3
"""The first test: candidate inputs from the depth-chart theory documents, on the selection split.

Fit to 2018-19 .. 2022-23, score the openings of 2023-24. Nothing of 2024-25 or later is read.

Pair inputs (added to the competition term, summed over the pairs of a five):
  mutual_fill   fill_ij + fill_ji                       starter model of "Probabilistic Depth Charts": psi_ij from substitution affinity
  log_lift      log (together + k) / (expected + k)     complementarity: time together against what the two players' minutes imply
  conflict      K(pos) (1 - together / seconds), both ways      "Depth Chart Conflict": x' Y x
  depth_edge    exclusivity x fill x plays_more, both ways      the three-factor edge Pr(i > j) of the paper's minimal implementation
Player input:
  ctx_dev       start rate in this season's games with a like availability of the core players, less the season's start rate,
                shrunk by its evidence: theta_i as a function of the health context

Kept as the record behind Section 9 of docs/theory/depth_chart_theory.pdf. It is not part of the spoke: the package does not
import it and the nightly update does not run it. It was written for the package as it stood at commit 7581c43, before the chosen
inputs entered it, so run it against an export of that commit:

    git archive 7581c43 nba_depth_chart | tar -x -C <folder>
    DEPTH_CHART_REPO=<folder> DEPTH_CHART_SCRATCH=<folder for the cached openings> python <this script> ...
"""
import itertools
import os
import pickle
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

REPO = os.environ["DEPTH_CHART_REPO"]                     # an export of commit 7581c43 (see above)
sys.path.insert(0, REPO)
from nba_depth_chart import chart as C  # noqa: E402
from nba_depth_chart.build import Inputs  # noqa: E402
from nba_depth_chart.history import FEATURES, PAIR_STATS  # noqa: E402
from nba_depth_chart.replacement import rates, vacancy_inputs  # noqa: E402

HERE = Path(os.environ.get("DEPTH_CHART_SCRATCH", tempfile.gettempdir()))       # where the openings are cached
CACHE = HERE / "ops_to_2024.pkl"
_F = {f: k for k, f in enumerate(FEATURES)}
_P = {p: k for k, p in enumerate(PAIR_STATS)}
KAPPA_S = 600.0
PAIR_X = ["mutual_fill", "log_lift", "conflict", "depth_edge"]
PLAYER_X = ["ctx_dev"]
FIT_TO, SCORED = 2023, 2024
RIDGE = C.RIDGE


def pair_features(P, roles):
    r = rates(P, roles)
    s = lambda n: P[..., _P[n]]  # noqa: E731
    fill = r["fill"]
    tog, sec_j, games = s("together"), s("seconds"), s("compared")
    sec_i = sec_j.T
    expected = np.where(games > 0, sec_i * sec_j / np.maximum(2880.0 * games, 1e-9), 0.0)
    lift = np.log((tog + KAPPA_S) / (expected + KAPPA_S))
    k = roles[:, :5] @ np.arange(5.0)
    near = np.exp(-0.7 * np.abs(k[:, None] - k[None, :]))
    excl = 1.0 - tog / (sec_j + KAPPA_S)
    conflict = near * excl
    edge = excl * fill * r["plays_more"]
    W = np.stack([fill + fill.T, 0.5 * (lift + lift.T), conflict + conflict.T, edge + edge.T], axis=-1)
    i = np.arange(len(W))
    W[i, i, :] = 0.0
    return W


def ctx_dev(r, hist, K=8, lam=1.0, fade=0.98, kappa=1.0):
    m = len(r.members)
    past = [h for h in hist if h[0] == r.season]
    if not past:
        return np.zeros(m)
    core = np.argsort(-r.feats[:, _F["minutes_long"]], kind="stable")[:K]
    core_ids, tonight = r.members[core].tolist(), r.available[core].tolist()
    ids = r.members.tolist()
    num, den = np.zeros(m), np.zeros(m)
    for age, (_, av, st) in enumerate(reversed(past)):
        h = sum((p in av) != t for p, t in zip(core_ids, tonight))
        w = np.exp(-lam * h) * fade ** age
        if w < 1e-4:
            continue
        num += w * np.array([p in st for p in ids])
        den += w * np.array([p in av for p in ids])
    rate = np.where(den > 0, num / np.maximum(den, 1e-12), 0.0)
    return np.where(den > 0, den / (den + kappa) * (rate - r.feats[:, _F["local_rate"]]), 0.0)


def build_ops():
    inputs = Inputs.read(f"{SCORED}-07-01")
    rows, _ = inputs.walk()
    out, builds, hist = [], {}, {}
    for r in rows:
        a = r.available
        b = C.projected_build(r.feats, r.roles, a)
        builds[(r.game_id, r.team_id)] = b
        h = hist.setdefault(r.team_id, [])
        if r.started is not None and int(r.started.sum()) == 5:
            v = vacancy_inputs(r.feats, r.roles, r.pairs, a)
            o = dict(key=(r.game_id, r.team_id), season=r.season, date=r.date, prior=C.priority_inputs(r.feats)[a], vacancy=v[a], roles=r.roles[a],
                     feats=r.feats[a], started=r.started[a], own_build=b, opponent=r.opponent,
                     W=pair_features(r.pairs, r.roles)[np.ix_(a, a)].astype(np.float32), px=ctx_dev(r, h)[a][:, None])
            out.append(o)
        if r.started is not None:
            h.append((r.season, frozenset(r.members[a].tolist()), frozenset(r.members[r.started].tolist())))
    for o in out:
        o["opponent_build"] = builds.get((o["key"][0], o["opponent"]))
    return out


def combos(n):
    return np.array(list(itertools.combinations(range(n), 5)), dtype=int).reshape(-1, 5)


def groups_of(ops, mean):
    by_n = {}
    for o in ops:
        by_n.setdefault(len(o["started"]), []).append(o)
    G = []
    for n, os in sorted(by_n.items()):
        Z = C.fives(n)
        cb = combos(n)
        R = np.stack([o["roles"] for o in os])
        opp = np.stack([np.zeros(3) if o["opponent_build"] is None else o["opponent_build"] - mean for o in os])
        X = np.concatenate([np.stack([o["prior"] for o in os]), np.stack([o["vacancy"] for o in os]), np.stack([o["px"] for o in os]),
                            np.stack([C.build(o["roles"]) for o in os]) * opp[:, None, :]], axis=-1)
        y = np.array([np.flatnonzero((Z == o["started"]).all(1))[0] for o in os])
        Cc = np.concatenate([C.competition(Z, R[a:a + 256]).astype(np.float32) for a in range(0, len(os), 256)])
        E = np.stack([sum(o["W"][cb[:, a], cb[:, b]] for a, b in itertools.combinations(range(5), 2)) for o in os]).astype(np.float32)
        G.append((Z, X, np.concatenate([Cc, E], axis=-1), y, os))
    return G


NX = len(C.PRIORITY) + len(C.VACANCY)                       # 16; then PLAYER_X, then the 3 opponent inputs
XNAMES = C.PRIORITY + C.VACANCY + PLAYER_X + C.OPPONENT
CNAMES = C.PAIR + PAIR_X


def select(G, names):
    xc = [k for k, n in enumerate(XNAMES) if n not in PLAYER_X or n in names]
    cc = [k for k, n in enumerate(CNAMES) if n not in PAIR_X or n in names]
    return [(Z, np.ascontiguousarray(X[..., xc]), np.ascontiguousarray(Cc[..., cc]), y, os) for Z, X, Cc, y, os in G], [XNAMES[k] for k in xc], [CNAMES[k] for k in cc]


def fit(G, w0=None):
    N = sum(len(g[3]) for g in G)
    d, k = G[0][1].shape[-1], G[0][2].shape[-1]

    def objective(w):
        tot, grad = 0.5 * RIDGE * w @ w, RIDGE * w
        for Z, X, Cc, y, _ in G:
            for a in range(0, len(y), 512):
                x, c, t = X[a:a + 512], Cc[a:a + 512], y[a:a + 512]
                i = np.arange(len(t))
                u = (x @ w[:d]) @ Z.T + c @ w[d:]
                top = u.max(1, keepdims=True)
                e = np.exp(u - top)
                s = e.sum(1, keepdims=True)
                tot += float((top[:, 0] + np.log(s[:, 0]) - u[i, t]).sum())
                r = e / s
                r[i, t] -= 1.0
                grad[:d] += np.einsum("bn,bnd->d", r @ Z, x)
                grad[d:] += np.einsum("bc,bck->k", r, c)
        return tot / N, grad / N
    res = minimize(objective, np.zeros(d + k) if w0 is None else w0, jac=True, method="L-BFGS-B", options=dict(maxiter=500, ftol=1e-12, gtol=1e-7))
    return res.x, float(res.fun), bool(res.success), int(res.nit)


def score(G, w):
    d = G[0][1].shape[-1]
    rec = []
    for Z, X, Cc, y, os in G:
        for a in range(0, len(y), 512):
            x, c, t = X[a:a + 512], Cc[a:a + 512], y[a:a + 512]
            u = (x @ w[:d]) @ Z.T + c @ w[d:]
            lp = u - np.logaddexp.reduce(u, axis=1, keepdims=True)
            for b, o in enumerate(os[a:a + 512]):
                prev = o["feats"][:, _F["prev_started"]] > 0
                rec.append((o["key"][0], o["key"][1], -lp[b, t[b]], float(np.argmax(lp[b]) == t[b]), prev.sum() < 5, bool((prev == o["started"]).all())))
    rec.sort(key=lambda r: (r[0], r[1]))
    return dict(game=np.array([r[0] for r in rec]), loss=np.array([r[2] for r in rec]), exact=np.array([r[3] for r in rec]),
                missing=np.array([r[4] for r in rec]), same=np.array([r[5] for r in rec]))


def interval(d, games, k, n=2000, seed=0):
    """90% interval of the mean of d over the openings k, resampling games."""
    rng = np.random.default_rng(seed)
    ug, inv = np.unique(games, return_inverse=True)
    S = np.bincount(inv, weights=d * k, minlength=len(ug))
    M = np.bincount(inv, weights=k.astype(float), minlength=len(ug))
    pick = rng.integers(0, len(ug), size=(n, len(ug)))
    m = S[pick].sum(1) / np.maximum(M[pick].sum(1), 1)
    return np.quantile(m, [0.05, 0.95])


def line(name, s, base=None):
    g = dict(all=np.ones(len(s["loss"]), bool), missing=s["missing"], changed=~s["missing"] & ~s["same"], unchanged=~s["missing"] & s["same"])
    out = f"{name:44s}"
    for label, k in g.items():
        out += f" | {label} {s['loss'][k].mean():.4f} {100 * s['exact'][k].mean():5.1f}%"
    if base is not None:
        for label in ("all", "missing", "changed"):
            k = g[label]
            lo, hi = interval(s["loss"] - base["loss"], s["game"], k)
            out += f" | d_{label} {(s['loss'][k] - base['loss'][k]).mean():+.4f} [{lo:+.4f},{hi:+.4f}]"
    return out


def main():
    t0 = time.time()
    if CACHE.exists():
        ops = pickle.loads(CACHE.read_bytes())
    else:
        ops = build_ops()
        CACHE.write_bytes(pickle.dumps(ops))
    print(f"openings {len(ops)}  ({time.time() - t0:.0f}s)", flush=True)
    train = [o for o in ops if o["season"] <= FIT_TO]
    test = [o for o in ops if o["season"] == SCORED]
    mean = np.mean([o["own_build"] for o in train], axis=0)
    Gtr, Gte = groups_of(train, mean), groups_of(test, mean)
    print(f"fit {len(train)}  scored {len(test)}  groups built ({time.time() - t0:.0f}s)", flush=True)
    forms = [[]] + [[n] for n in PAIR_X + PLAYER_X] + [PAIR_X + PLAYER_X]
    forms += [list(f) for f in sys.argv[1:] and [a.split("+") for a in sys.argv[1:]]]
    base = None
    w_base = names_base = None
    for names in forms:
        gtr, xn, cn = select(Gtr, names)
        gte, _, _ = select(Gte, names)
        w0 = None
        if w_base is not None:                                  # start from the chosen form's weights, new inputs at zero
            w0 = np.array([w_base[names_base.index(n)] if n in names_base else 0.0 for n in xn + cn])
        w, f, ok, nit = fit(gtr, w0)
        s = score(gte, w)
        label = "chosen form" if not names else "+ " + ", ".join(names)
        print(line(label, s, base), f"| fit {f:.4f} ok={ok} it={nit} ({time.time() - t0:.0f}s)", flush=True)
        new = {n: round(float(v), 3) for n, v in zip(xn + cn, w) if n in names or n in C.PAIR}
        print(f"    weights {new}", flush=True)
        if not names:
            base, w_base, names_base = s, w, xn + cn


if __name__ == "__main__":
    main()

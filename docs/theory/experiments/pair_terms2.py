#!/usr/bin/env python3
"""The second test: choosing among the inputs of docs/theory, on the selection split.

Fit to 2018-19 .. 2022-23, score the openings of 2023-24. Nothing of 2024-25 or later is read.
  1. what in the depth edge matters: its three factors, its constant, and whether it should differ by starter status
  2. forward selection among the five inputs of the first test, starting from the depth edge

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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pair_terms import ctx_dev, interval  # noqa: E402

HERE = Path(os.environ.get("DEPTH_CHART_SCRATCH", tempfile.gettempdir()))       # where the openings are cached
_F = {f: k for k, f in enumerate(FEATURES)}
_P = {p: k for k, p in enumerate(PAIR_STATS)}
RIDGE = C.RIDGE
PLAYER_X = ["ctx_dev"]


def build_ops(before: str):
    rows, _ = Inputs.read(before).walk()
    out, builds, hist = [], {}, {}
    for r in rows:
        a = r.available
        b = C.projected_build(r.feats, r.roles, a)
        builds[(r.game_id, r.team_id)] = b
        h = hist.setdefault(r.team_id, [])
        if r.started is not None and int(r.started.sum()) == 5:
            v = vacancy_inputs(r.feats, r.roles, r.pairs, a)
            rt = rates(r.pairs, r.roles)
            s = lambda n: r.pairs[..., _P[n]][np.ix_(a, a)].astype(np.float32)  # noqa: E731
            k = r.roles[:, :5] @ np.arange(5.0)
            near = np.exp(-0.7 * np.abs(k[:, None] - k[None, :]))
            out.append(dict(key=(r.game_id, r.team_id), season=r.season, date=r.date, prior=C.priority_inputs(r.feats)[a], vacancy=v[a], roles=r.roles[a],
                            feats=r.feats[a], started=r.started[a], own_build=b, opponent=r.opponent, px=ctx_dev(r, h)[a][:, None],
                            fill=rt["fill"][np.ix_(a, a)].astype(np.float32), more=rt["plays_more"][np.ix_(a, a)].astype(np.float32),
                            tog=s("together"), sec=s("seconds"), games=s("compared"), near=near[np.ix_(a, a)].astype(np.float32)))
        if r.started is not None:
            h.append((r.season, frozenset(r.members[a].tolist()), frozenset(r.members[r.started].tolist())))
    for o in out:
        o["opponent_build"] = builds.get((o["key"][0], o["opponent"]))
    return out


def pair_matrix(o, name):
    """(n, n) symmetric, zero on the diagonal."""
    kappa = 600.0
    block = None
    if name.rsplit("_", 1)[-1] in ("ss", "sb", "bb", "ns"):
        name, block = name.rsplit("_", 1)
    if name.startswith("depth_edge_k"):
        kappa, name = float(name[len("depth_edge_k"):]), "depth_edge"
    fill, tog, sec, more = (o[k].astype(np.float64) for k in ("fill", "tog", "sec", "more"))
    excl = 1.0 - tog / (sec + kappa)
    if name == "mutual_fill":
        W = fill + fill.T
    elif name == "log_lift":
        g = o["games"].astype(np.float64)
        e = np.where(g > 0, sec.T * sec / np.maximum(2880.0 * g, 1e-9), 0.0)
        W = np.log((tog + kappa) / (e + kappa)); W = 0.5 * (W + W.T)
    elif name == "conflict":
        W = o["near"] * excl; W = W + W.T
    elif name == "depth_edge":
        W = excl * fill * more; W = W + W.T
    elif name == "edge_no_minutes":
        W = excl * fill; W = W + W.T
    elif name == "edge_no_exclusivity":
        W = fill * more; W = W + W.T
    else:
        raise KeyError(name)
    if block:
        s = (o["feats"][:, _F["prev_started"]] > 0).astype(np.float64)
        m = dict(ss=np.outer(s, s), bb=np.outer(1 - s, 1 - s))
        m["sb"] = 1.0 - m["ss"] - m["bb"]
        m["ns"] = 1.0 - m["ss"]
        W = W * m[block]
    W = W.copy(); np.fill_diagonal(W, 0.0)
    return W


_COMBOS = {}


def combos(n):
    if n not in _COMBOS:
        _COMBOS[n] = np.array(list(itertools.combinations(range(n), 5)), dtype=int).reshape(-1, 5)
    return _COMBOS[n]


def base_groups(ops, mean):
    by_n = {}
    for o in ops:
        by_n.setdefault(len(o["started"]), []).append(o)
    G = []
    for n, os in sorted(by_n.items()):
        Z = C.fives(n)
        R = np.stack([o["roles"] for o in os])
        opp = np.stack([np.zeros(3) if o["opponent_build"] is None else o["opponent_build"] - mean for o in os])
        X = np.concatenate([np.stack([o["prior"] for o in os]), np.stack([o["vacancy"] for o in os]), np.stack([C.build(o["roles"]) for o in os]) * opp[:, None, :],
                            np.stack([o["px"] for o in os])], axis=-1)
        y = np.array([np.flatnonzero((Z == o["started"]).all(1))[0] for o in os])
        Cc = np.concatenate([C.competition(Z, R[a:a + 256]).astype(np.float32) for a in range(0, len(os), 256)])
        G.append((Z, X, Cc, y, os))
    return G


XBASE = C.PRIORITY + C.VACANCY + C.OPPONENT


def select(G, names):
    """Groups with the inputs of one form: player inputs then pair inputs."""
    px = [n for n in names if n in PLAYER_X]
    pair = [n for n in names if n not in PLAYER_X]
    out = []
    for Z, X, Cc, y, os in G:
        cb = combos(Z.shape[1])
        x = X if px else X[..., :len(XBASE)]
        if pair:
            E = np.stack([np.stack([sum(W[cb[:, a], cb[:, b]] for a, b in itertools.combinations(range(5), 2)) for W in (pair_matrix(o, n) for n in pair)], axis=-1)
                          for o in os]).astype(np.float32)
            c = np.concatenate([Cc, E], axis=-1)
        else:
            c = Cc
        out.append((Z, np.ascontiguousarray(x), c, y, os))
    return out, XBASE + px, C.PAIR + pair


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


def line(name, s, refs):
    g = dict(all=np.ones(len(s["loss"]), bool), missing=s["missing"], changed=~s["missing"] & ~s["same"], unchanged=~s["missing"] & s["same"])
    out = f"{name:52s}"
    for label, k in g.items():
        out += f" | {label} {s['loss'][k].mean():.4f} {100 * s['exact'][k].mean():5.1f}%"
    for rname, ref in refs:
        lo, hi = interval(s["loss"] - ref["loss"], s["game"], g["all"])
        out += f" | vs {rname} {(s['loss'] - ref['loss']).mean():+.4f} [{lo:+.4f},{hi:+.4f}]"
    return out


class Bench:
    def __init__(self, ops, fit_to, scored, t0):
        train = [o for o in ops if o["season"] <= fit_to]
        test = [o for o in ops if o["season"] == scored]
        mean = np.mean([o["own_build"] for o in train], axis=0)
        self.Gtr, self.Gte, self.t0 = base_groups(train, mean), base_groups(test, mean), t0
        self.done = {}
        print(f"fit {len(train)}  scored {len(test)}  ({time.time() - t0:.0f}s)", flush=True)

    def run(self, names, start=None, refs=()):
        key = tuple(names)
        if key in self.done:
            return self.done[key]
        gtr, xn, cn = select(self.Gtr, names)
        gte, _, _ = select(self.Gte, names)
        w0 = None
        if start is not None:
            sw, sn = start
            w0 = np.array([sw[sn.index(n)] if n in sn else 0.0 for n in xn + cn])
        w, f, ok, nit = fit(gtr, w0)
        s = score(gte, w)
        label = "chosen form" if not names else "+ " + ", ".join(names)
        print(line(label, s, [(n, self.done[k][0]) for n, k in refs]), f"| fit {f:.4f} ok={ok} it={nit} ({time.time() - self.t0:.0f}s)", flush=True)
        print("    weights", {n: round(float(v), 3) for n, v in zip(xn + cn, w) if n in names or n in C.PAIR}, flush=True)
        self.done[key] = (s, w, xn + cn)
        return self.done[key]


def main():
    t0 = time.time()
    cache = HERE / "ops2_to_2024.pkl"
    if cache.exists():
        ops = pickle.loads(cache.read_bytes())
    else:
        ops = build_ops("2024-07-01")
        cache.write_bytes(pickle.dumps(ops))
    print(f"openings {len(ops)}  ({time.time() - t0:.0f}s)", flush=True)
    B = Bench(ops, 2023, 2024, t0)
    _, w, n = B.run([])
    base = (w, n)
    B.run(["depth_edge"], base, refs=[("chosen", ())])
    _, w, n = B.done[("depth_edge",)][0], B.done[("depth_edge",)][1], B.done[("depth_edge",)][2]
    edge = (w, n)
    print("-- what in the depth edge matters", flush=True)
    for form in (["edge_no_minutes"], ["edge_no_exclusivity"], ["depth_edge_k300"], ["depth_edge_k1200"], ["depth_edge_ss", "depth_edge_sb", "depth_edge_bb"]):
        B.run(form, base, refs=[("chosen", ()), ("depth_edge", ("depth_edge",))])
    print("-- forward selection from the depth edge", flush=True)
    current, start = ["depth_edge"], edge
    rest = ["mutual_fill", "log_lift", "conflict", "ctx_dev"]
    while rest:
        best = None
        for c in rest:
            s, w, n = B.run(current + [c], start, refs=[("chosen", ()), ("step before", tuple(current))])
            if best is None or s["loss"].mean() < best[1]:
                best = (c, s["loss"].mean(), w, n)
        gain = B.done[tuple(current)][0]["loss"].mean() - best[1]
        print(f"-- best addition: {best[0]}  gain {gain:.4f}", flush=True)
        if gain < 0.002:
            break
        current, start = current + [best[0]], (best[2], best[3])
        rest.remove(best[0])
    print(f"-- selected: {current}", flush=True)
    blocks = [x for n in current for x in ([f"{n}_ss", f"{n}_sb", f"{n}_bb"] if n in ("depth_edge", "conflict") else [n])]
    B.run(blocks, base, refs=[("chosen", ()), ("selected", tuple(current))])


if __name__ == "__main__":
    main()

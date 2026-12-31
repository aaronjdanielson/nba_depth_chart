"""A learned (neural) energy for the starting chart, beside its linear one.

P(F | available) is proportional to exp u(F): the chart in service is an energy-based model whose energy is linear in its inputs.
Here u(F) = the linear energy of M0 + g(F), a small network:

    N1  player net   g = sum over the five of a . tanh(W x_j + b)                                   (16 hidden)
    N2  + pair net   + sum over its ten pairs of c . tanh(P [x_i + x_j, x_i * x_j, pair_ij] + e)     (8 hidden)
    N3  + five net   + d . tanh(R sum_j tanh(V x_j + f) + h)                                         (8 and 8 hidden)

x_j: a player's priority, vacancy and role inputs, standardized on the fit's seasons; pair_ij: the chart's pair inputs. Exact
likelihood over every five, L-BFGS-B with the exact gradient: the linear part first (M0, as chart.fit), then everything from there
(network inits seed 0, output weights zero). The rule, written before scoring, is in docs/literature_ideas.md.

    python experiments/neural_energy.py walk              # the openings of a walk to 1 July 2025 (as experiments/stacking.py)
    python experiments/neural_energy.py check             # the gradient against finite differences
    python experiments/neural_energy.py m0 2022           # M0 fitted to <= 2021-22 (also 2023, 2024), the start of every fit
    python experiments/neural_energy.py inner N1 0.01     # fitted to <= 2021-22 with lambda 1e-2 (and 1e-3), scored on 2022-23
    python experiments/neural_energy.py pick N1           # the lambda with the lower 2022-23 log loss
    python experiments/neural_energy.py choose N1         # fitted to <= 2022-23, scored on 2023-24
    python experiments/neural_energy.py rule              # the rule on 2023-24, against M0
    python experiments/neural_energy.py confirm N2        # the chosen form only: fitted to <= 2023-24, scored on 2024-25

Read-only on the hub and the repository; writes to DEPTH_CHART_SCRATCH/neural."""
import json
import pickle
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parent))
from context import C, SCRATCH, against_m0, log  # noqa: E402
from nba_depth_chart.build import Inputs, version_dir  # noqa: E402

OUT = SCRATCH / "neural"
FORMS = {"N1": dict(player=16), "N2": dict(player=16, pair=8), "N3": dict(player=16, five=(8, 8))}
ORDER = ["N1", "N2", "N3"]
LAMBDAS = [1e-2, 1e-3]
MAXITER = 3000
CELLS = 1_500_000               # fives times openings in one batch


@lru_cache(maxsize=32)
def incidence(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(upper-triangle pairs i, j of n players; (C(n, 5), pairs) 1 where the pair is in the five)"""
    i, j = np.triu_indices(n, 1); at = {(a, b): q for q, (a, b) in enumerate(zip(i, j))}; fi, fj = C.five_pairs(n)
    M = np.zeros((len(fi), len(i)), np.float32)
    for k in range(10):
        M[np.arange(len(fi)), [at[(a, b)] for a, b in zip(fi[:, k], fj[:, k])]] = 1.0
    return i, j, M


class Data:
    """The openings of some seasons, grouped by how many players were available, as chart.fit groups them."""

    def __init__(self, ops, mean_build, mu=None, sd=None):
        self.n = len(ops); self.groups = []; by: dict = {}
        H = np.concatenate([self.net_inputs(o) for o in ops]); self.mu = H.mean(0) if mu is None else mu
        self.sd = np.maximum(H.std(0), 1e-6) if sd is None else sd
        for o in ops:
            by.setdefault(len(o.started), []).append(o)
        for n, os in sorted(by.items()):
            Z = C.fives(n); R = np.stack([o.roles for o in os])
            opp = np.stack([np.zeros(3) if o.opponent_build is None else o.opponent_build - mean_build for o in os])
            X = np.concatenate([np.stack([o.prior for o in os]), np.stack([o.vacancy for o in os]), np.stack([C.build(o.roles) for o in os]) * opp[:, None, :]], -1)
            y = np.array([np.flatnonzero((Z == o.started).all(1))[0] for o in os])
            K = np.concatenate([np.concatenate([C.competition(Z, R[a:a + 256]).astype(np.float32) for a in range(0, len(os), 256)]),
                                np.stack([C.pair_sums(o.pair) for o in os]).astype(np.float32),
                                np.stack([C.five_inputs(Z, o.roles, o.five).astype(np.float32) for o in os])], -1)
            Hn = (np.stack([self.net_inputs(o) for o in os]) - self.mu) / self.sd
            i, j, _ = incidence(n); Pr = np.stack([o.pair[i, j] for o in os])
            self.groups.append((Z, X, K, y, Hn, Pr))
        self.d, self.k, self.p = self.groups[0][1].shape[-1], self.groups[0][2].shape[-1], self.groups[0][4].shape[-1]

    @staticmethod
    def net_inputs(o):
        return np.concatenate([o.prior, o.vacancy, o.roles], 1)


def shapes(form: dict, d: int, k: int, p: int) -> dict:
    s = dict(wl=(d,), wc=(k,))
    if "player" in form:
        h = form["player"]; s.update(W1=(p, h), b1=(h,), a1=(h,))
    if "pair" in form:
        h = form["pair"]; s.update(Pm=(2 * p + len(C.PAIR_HISTORY), h), e=(h,), cp=(h,))
    if "five" in form:
        h3, h4 = form["five"]; s.update(V=(p, h3), f=(h3,), R=(h3, h4), hb=(h4,), dd=(h4,))
    return s


def unpack(theta, sh):
    out, a = {}, 0
    for name, s in sh.items():
        m = int(np.prod(s)); out[name] = theta[a:a + m].reshape(s); a += m
    return out


def init(sh, seed=0):
    rng = np.random.default_rng(seed); t = {}
    for name, s in sh.items():
        if name in ("W1", "Pm", "V", "R"):
            t[name] = rng.normal(0, 1 / np.sqrt(s[0]), s)
        else:
            t[name] = np.zeros(s)
    return np.concatenate([t[n].ravel() for n in sh])


def _sum2(a, b):
    """sum over the leading axes of a[..., i] * b[..., h]: (i, h), as one matrix product"""
    return a.reshape(-1, a.shape[-1]).T @ b.reshape(-1, b.shape[-1])


def forward(t, Z, X, K, Hn, Pr, want_grad, r_fn=None):
    """Energies u (b, C) and, given r = dLoss/du (from r_fn(u)), the loss and the gradient as a dict."""
    s = X @ t["wl"]; cache = {}
    if "W1" in t:
        A = np.tanh(Hn @ t["W1"] + t["b1"]); s = s + A @ t["a1"]; cache["A"] = A
    u = s @ Z.T + (K @ t["wc"].astype(np.float32))
    if "Pm" in t:
        n = Z.shape[1]; i, j, M = incidence(n); Q = np.concatenate([Hn[:, i] + Hn[:, j], Hn[:, i] * Hn[:, j], Pr], -1)
        B = np.tanh(Q @ t["Pm"] + t["e"]); u = u + (B @ t["cp"]) @ M.T; cache.update(Q=Q, B=B, M=M)
    if "V" in t:
        Phi = np.tanh(Hn @ t["V"] + t["f"]); S = Z @ Phi; G = np.tanh(S @ t["R"] + t["hb"]); u = u + G @ t["dd"]
        cache.update(Phi=Phi, S=S, G=G)
    if not want_grad:
        return u, None, None
    loss, r = r_fn(u); g = {}
    gs = r @ Z; g["wl"] = _sum2(gs[..., None], X)[0]; g["wc"] = (r.astype(np.float32)[:, None, :] @ K).sum((0, 1)).astype(np.float64)
    if "W1" in t:
        A = cache["A"]; g["a1"] = _sum2(gs[..., None], A)[0]; dp = gs[..., None] * t["a1"] * (1 - A * A)
        g["W1"] = _sum2(Hn, dp); g["b1"] = dp.sum((0, 1))
    if "Pm" in t:
        Q, B, M = cache["Q"], cache["B"], cache["M"]; gp = r @ M; g["cp"] = _sum2(gp[..., None], B)[0]
        dp = gp[..., None] * t["cp"] * (1 - B * B); g["Pm"] = _sum2(Q, dp); g["e"] = dp.sum((0, 1))
    if "V" in t:
        Phi, S, G = cache["Phi"], cache["S"], cache["G"]; g["dd"] = _sum2(r[..., None], G)[0]; dG = r[..., None] * t["dd"] * (1 - G * G)
        g["R"] = _sum2(S, dG); g["hb"] = dG.sum((0, 1)); dPhi = Z.T @ (dG @ t["R"].T)
        dp = dPhi * (1 - Phi * Phi); g["V"] = _sum2(Hn, dp); g["f"] = dp.sum((0, 1))
    return u, loss, g


def softmax_loss(y):
    def f(u):
        i = np.arange(len(y)); top = u.max(1, keepdims=True); e = np.exp(u - top); s = e.sum(1, keepdims=True)
        loss = float((top[:, 0] + np.log(s[:, 0]) - u[i, y]).sum()); r = e / s; r[i, y] -= 1.0
        return loss, r
    return f


def batches(data):
    for Z, X, K, y, Hn, Pr in data.groups:
        b = max(1, CELLS // len(Z))
        for a in range(0, len(y), b):
            yield Z, X[a:a + b], K[a:a + b], y[a:a + b], Hn[a:a + b], Pr[a:a + b]


def objective(theta, data, sh, lam, ridge=C.RIDGE, free=None):
    t = unpack(theta, sh); tot = 0.0; grad = {n: np.zeros(s) for n, s in sh.items()}
    for Z, X, K, y, Hn, Pr in batches(data):
        _, loss, g = forward(t, Z, X, K, Hn, Pr, True, softmax_loss(y)); tot += loss
        for n in g:
            grad[n] += g[n]
    tot /= data.n; out = []
    for n in sh:
        w = ridge if n in ("wl", "wc") else lam; tot += 0.5 * w * float((t[n] ** 2).sum()); out.append((grad[n] / data.n + w * t[n]).ravel())
    out = np.concatenate(out)
    if free is not None:
        out = out * free
    return tot, out


def losses(theta, data, sh):
    """(log loss, whether the most likely five is right) per opening, in the order of ``order``."""
    t = unpack(theta, sh); loss, right = [], []
    for Z, X, K, y, Hn, Pr in batches(data):
        u, _, _ = forward(t, Z, X, K, Hn, Pr, False); top = u.max(1); lse = top + np.log(np.exp(u - top[:, None]).sum(1))
        loss.append(lse - u[np.arange(len(y)), y]); right.append((u.argmax(1) == y).astype(float))
    return np.concatenate(loss), np.concatenate(right)


def order(ops):
    """The openings in the order Data visits them (grouped by size, stable)."""
    by: dict = {}
    for q, o in enumerate(ops):
        by.setdefault(len(o.started), []).append(q)
    return [q for n in sorted(by) for q in by[n]]


def fit_form(name, lam, cut, seed=0):
    d = pickle.loads((OUT / "ops.pkl").read_bytes()); ops, k = d["ops"], d["constants"]
    tr = [o for o in ops if o.season <= cut]; te = [o for o in ops if o.season == cut + 1]
    m0 = pickle.loads((OUT / f"m0_{cut}.pkl").read_bytes()); log(name, lam, cut, "M0", m0.report)
    mean = m0.opponent_mean; Dtr = Data(tr, mean); Dte = Data(te, mean, Dtr.mu, Dtr.sd); sh = shapes(FORMS[name], Dtr.d, Dtr.k, Dtr.p)
    theta = init(sh, seed); t = unpack(theta, sh)
    t["wl"][:] = np.r_[m0.priority, m0.vacancy, m0.opponent]; t["wc"][:] = np.r_[m0.pair, m0.five]
    l0, _ = losses(theta, Dte, sh); qte = order(te); base = np.empty(len(te)); base[qte] = l0
    log(name, "M0 as the start: next season", round(float(base.mean()), 4))
    res = minimize(objective, theta, args=(Dtr, sh, lam), jac=True, method="L-BFGS-B", options=dict(maxiter=MAXITER, ftol=1e-13, gtol=1e-8))
    a, b = losses(res.x, Dte, sh); loss, exact = np.empty(len(te)), np.empty(len(te)); loss[qte], exact[qte] = a, b
    report = dict(n_openings=len(tr), mean_loss=float(res.fun), converged=bool(res.success), steps=int(res.nit), message=str(res.message), lam=lam)
    log(name, lam, cut, report, "; next season", round(float(loss.mean()), 4), "M0 start", round(float(base.mean()), 4))
    return dict(form=name, cut=cut, lam=lam, keys=[o.key for o in te], loss=loss, exact=exact, start_loss=base, report=report, weights={"lambda": lam},
                theta=res.x, shapes=sh, mu=Dtr.mu, sd=Dtr.sd)


def main():
    cmd = sys.argv[1]; OUT.mkdir(parents=True, exist_ok=True)
    if cmd == "walk":
        k = C.Chart.load(version_dir("2026-12-22_last_game") / "chart.json").constants
        rows, _ = Inputs.read("2025-07-01").walk(True, k); ops = C.openings(rows, k); log("walk and openings", len(ops))
        (OUT / "ops.pkl").write_bytes(pickle.dumps(dict(ops=ops, constants=k)))
    elif cmd == "check":
        d = pickle.loads((OUT / "ops.pkl").read_bytes()); ops = [o for o in d["ops"] if o.season == 2020][:60]
        D = Data(ops, np.mean([o.own_build for o in ops], 0))
        for name in ORDER:
            sh = shapes(FORMS[name], D.d, D.k, D.p); rng = np.random.default_rng(1); th = rng.normal(0, 0.3, sum(int(np.prod(s)) for s in sh.values()))
            f, g = objective(th, D, sh, 1e-3); worst = 0.0
            for q in rng.choice(len(th), 40, replace=False):
                e = np.zeros_like(th); e[q] = 1e-6; num = (objective(th + e, D, sh, 1e-3)[0] - objective(th - e, D, sh, 1e-3)[0]) / 2e-6
                worst = max(worst, abs(num - g[q]) / max(1.0, abs(num)))
            log(name, len(th), "weights; largest gradient error", f"{worst:.2e}")
    elif cmd == "m0":
        cut = int(sys.argv[2]); d = pickle.loads((OUT / "ops.pkl").read_bytes())
        m0 = C.fit([o for o in d["ops"] if o.season <= cut], constants=d["constants"], maxiter=20000); log("M0 fitted to", cut, m0.report)
        (OUT / f"m0_{cut}.pkl").write_bytes(pickle.dumps(m0))
    elif cmd == "inner":
        name, lam = sys.argv[2], float(sys.argv[3]); r = fit_form(name, lam, 2022)
        (OUT / f"inner_{name}_{lam:g}.json").write_text(json.dumps(dict(loss=float(r["loss"].mean()), start=float(r["start_loss"].mean()), report=r["report"]), indent=1))
    elif cmd == "pick":
        name = sys.argv[2]; out = {lam: json.loads((OUT / f"inner_{name}_{lam:g}.json").read_text()) for lam in LAMBDAS}
        best = min(out, key=lambda x: out[x]["loss"]); log(name, "inner", out, "chosen lambda", best)
        (OUT / f"inner_{name}.json").write_text(json.dumps(dict(by_lambda={f"{k:g}": v for k, v in out.items()}, lam=best), indent=1))
    elif cmd == "choose":
        name = sys.argv[2]; lam = json.loads((OUT / f"inner_{name}.json").read_text())["lam"]
        (OUT / f"choose_{name}.pkl").write_bytes(pickle.dumps(fit_form(name, lam, 2023)))
    elif cmd == "rule":
        out = {}
        for f in ORDER:
            r = pickle.loads((OUT / f"choose_{f}.pkl").read_bytes()); out[f] = against_m0(r); out[f]["report"] = r["report"]
            log("2023-24", json.dumps(out[f]))
        passing = [f for f in ORDER if out[f]["minus_M0"]["interval_90"][1] < 0]
        best = min(passing, key=lambda f: out[f]["minus_M0"]["diff"]) if passing else None
        chosen = next(f for f in ORDER if f in passing and out[f]["minus_M0"]["diff"] <= out[best]["minus_M0"]["diff"] + 0.001) if best else None
        out["rule"] = dict(passing=passing, best=best, chosen=chosen); log(json.dumps(out["rule"]))
        (OUT / "choice.json").write_text(json.dumps(out, indent=1))
    elif cmd == "confirm":
        name = sys.argv[2]; choice = json.loads((OUT / "choice.json").read_text())["rule"]["chosen"]
        assert name == choice, f"only the chosen form ({choice}) is scored on 2024-25"
        lam = json.loads((OUT / f"inner_{name}.json").read_text())["lam"]; r = fit_form(name, lam, 2024)
        res = against_m0(r); res["kept"] = res["minus_M0"]["interval_90"][1] < 0; res["report"] = r["report"]
        log("2024-25", json.dumps(res)); (OUT / "confirm.json").write_text(json.dumps(res, indent=1))
        (OUT / f"confirm_{name}.pkl").write_bytes(pickle.dumps(r))


if __name__ == "__main__":
    main()

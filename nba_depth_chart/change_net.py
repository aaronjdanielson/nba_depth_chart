"""Networks beside the every-change law's linear score (``docs/literature_ideas.md``, idea 8, form C3).

At a change in which the players Out leave the court, bench player j's score is the linear law's (``change.py``) plus

    a . tanh(W [x~_j, rho, r~_j] + b)                                                   the player network, PLAYER_HIDDEN units
    + sum over i in Out of c . tanh(P [r~_i + r~_j, r~_i * r~_j, cH_ij, rho] + e)      the leaver network, LEAVE_HIDDEN units

x_j is his inputs of the law (``change.BASE``), x~_j = (x_j - mx) / sx; rho the change's regimes as 0/1 (``change.REGIMES``); r_j
his inputs of the chart's network (``net.names()``: priority, vacancy with the game's available players, the five positions as 0/1,
scaled height; ``Chart.net_inputs``), r~_j = (r_j - mr) / sr; cH_ij the pair's history as the chart counts it
(``replacement.PAIR_HISTORY``, from ``replacement.pair_inputs``), unscaled. mx, sx, mr, sr are the means and standard deviations
(at least 1e-6) over the bench players of the fitted changes, not the chart's. A pair with no history together has the cH that
``replacement.pair_rates`` gives it, which depends on the two position steps alone (``unlisted_history``). The pair terms of a set
coming in are the linear law's.

Fitted by exact penalised maximum likelihood over every set that could have come in, as ``change.fit``, from a fitted linear law:
its weights are refitted with the networks and keep its ridge; the networks start with their output weights (a, c) and biases at
zero and their other weights drawn with seed 0 (normal, sd 1 / sqrt(fan-in)), carry ``PENALTY`` (0.5 lambda |theta|^2), and the solver
stops at ``STEPS`` steps, as the form was chosen and confirmed (it had not converged there)."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from nba_depth_chart import change as K
from nba_depth_chart import entry as E
from nba_depth_chart.games import POSITIONS
from nba_depth_chart.replacement import PAIR_HISTORY

PLAYER_HIDDEN, LEAVE_HIDDEN, PENALTY, STEPS = 16, 8, 1e-4, 1500
CHUNK = 4000                                    # changes in one batch of the fit


def chart_names() -> list[str]:
    from nba_depth_chart.net import names
    return names()


def unlisted_history(const: dict | None = None) -> np.ndarray:
    """(5, 5, len(PAIR_HISTORY)) cH of two players with no history together, by their position steps (0 guard .. 4 center), when
    they did not both start the team's last game (a player who is not on his team's list did not)."""
    from nba_depth_chart.history import FEATURES, PAIR_STATS
    from nba_depth_chart.replacement import CONSTANTS, pair_inputs
    out = np.zeros((len(POSITIONS), len(POSITIONS), len(PAIR_HISTORY)))
    for a in range(len(POSITIONS)):
        for b in range(len(POSITIONS)):
            roles = np.zeros((2, len(POSITIONS) + 1)); roles[0, a] = roles[1, b] = 1.0
            out[a, b] = pair_inputs(np.zeros((2, len(FEATURES))), roles, np.zeros((2, 2, len(PAIR_STATS))), CONSTANTS if const is None else const)[0, 1]
    return out


@dataclass
class ChangeNet:
    mx: np.ndarray; sx: np.ndarray                      # (len(change.BASE),)
    mr: np.ndarray; sr: np.ndarray                      # (len(chart_names()),)
    W: np.ndarray; b: np.ndarray; a: np.ndarray         # the player network: (len(BASE) + len(REGIMES) + len(chart_names()), PLAYER_HIDDEN), (PLAYER_HIDDEN,) twice
    P: np.ndarray; e: np.ndarray; c: np.ndarray         # the leaver network: (2 len(chart_names()) + len(PAIR_HISTORY) + len(REGIMES), LEAVE_HIDDEN), (LEAVE_HIDDEN,) twice
    report: dict = field(default_factory=dict)

    def part(self, base, regimes, r, r_out, history_out) -> np.ndarray:
        """(n,) the networks' part of each bench player's score: ``base`` (n, len(BASE)) his inputs of the law, ``regimes`` the change's
        (len(REGIMES),), ``r`` (n, len(chart_names())) the bench's chart inputs, ``r_out`` (k, ...) those of who left, ``history_out``
        (n, k, len(PAIR_HISTORY)) the cH of each bench player with each who left."""
        x = (np.asarray(base, np.float64) - self.mx) / self.sx; rho = np.asarray(regimes, np.float64); n = len(x)
        rj, ri = (np.asarray(r, np.float64) - self.mr) / self.sr, (np.asarray(r_out, np.float64) - self.mr) / self.sr
        s = np.tanh(np.concatenate([x, np.broadcast_to(rho, (n, len(rho))), rj], 1) @ self.W + self.b) @ self.a
        p = rj.shape[1]; Pa, Pb, Pq, Pr = self.P[:p], self.P[p:2 * p], self.P[2 * p:2 * p + len(PAIR_HISTORY)], self.P[2 * p + len(PAIR_HISTORY):]
        pre = (rj @ Pa)[:, None] + (ri @ Pa)[None] + (rj[:, None] * ri[None]) @ Pb + np.asarray(history_out, np.float64) @ Pq + rho @ Pr + self.e
        return s + (np.tanh(pre) @ self.c).sum(1)

    def to_dict(self, chart: str | None = None) -> dict:
        return dict(inputs=K.BASE, regimes=K.REGIMES, chart_inputs=chart_names(), pair_history=PAIR_HISTORY, chart=chart,
                    scale=dict(mx=self.mx.tolist(), sx=self.sx.tolist(), mr=self.mr.tolist(), sr=self.sr.tolist()),
                    player=dict(W=self.W.tolist(), b=self.b.tolist(), a=self.a.tolist()), leave=dict(P=self.P.tolist(), e=self.e.tolist(), c=self.c.tolist()),
                    report=self.report)

    @staticmethod
    def from_dict(d: dict, where) -> "ChangeNet":
        """Refuses networks whose inputs are not this code's, in its order, or whose weights are not of the code's shapes."""
        want = dict(inputs=K.BASE, regimes=K.REGIMES, chart_inputs=chart_names(), pair_history=PAIR_HISTORY)
        if any(d.get(k) != v for k, v in want.items()):
            raise ValueError(f"{where}: the networks' inputs are not this code's {want}")
        f = lambda x: np.array(x, dtype=np.float64)                                                                            # noqa: E731
        s, pl, lv = d["scale"], d["player"], d["leave"]
        net = ChangeNet(f(s["mx"]), f(s["sx"]), f(s["mr"]), f(s["sr"]), f(pl["W"]), f(pl["b"]), f(pl["a"]), f(lv["P"]), f(lv["e"]), f(lv["c"]), d.get("report", {}))
        nb, nr, nc, nq = len(K.BASE), len(K.REGIMES), len(chart_names()), len(PAIR_HISTORY)
        hp, hl = (net.W.shape[-1] if net.W.ndim == 2 else -1), (net.P.shape[-1] if net.P.ndim == 2 else -1)
        shapes = dict(mx=(nb,), sx=(nb,), mr=(nc,), sr=(nc,), W=(nb + nr + nc, hp), b=(hp,), a=(hp,), P=(2 * nc + nq + nr, hl), e=(hl,), c=(hl,))
        bad = [k for k, v in shapes.items() if getattr(net, k).shape != v or not np.isfinite(getattr(net, k)).all()]
        if bad or (net.sx <= 0).any() or (net.sr <= 0).any():
            raise ValueError(f"{where}: the networks' {bad or ['scale']} are not of the code's form")
        return net


# The fit. theta holds the linear law's weights (``change.NAMES``), then W, b, a, P, e, c.

def _shapes() -> dict:
    nb, nr, nc, nq = len(K.BASE), len(K.REGIMES), len(chart_names()), len(PAIR_HISTORY)
    return dict(W=(nb + nr + nc, PLAYER_HIDDEN), b=(PLAYER_HIDDEN,), a=(PLAYER_HIDDEN,), P=(2 * nc + nq + nr, LEAVE_HIDDEN), e=(LEAVE_HIDDEN,), c=(LEAVE_HIDDEN,))


def _unpack(theta):
    t, at = {"lin": theta[:len(K.NAMES)]}, len(K.NAMES)
    for name, s in _shapes().items():
        m = int(np.prod(s)); t[name] = theta[at:at + m].reshape(s); at += m
    return t


def scale(events: list[K.Event]) -> dict:
    """The means and standard deviations (at least 1e-6) of the bench players' inputs over ``events``."""
    X = np.concatenate([e.base for e in events]); R = np.concatenate([e.r for e in events])
    return dict(mx=X.mean(0).astype(np.float64), sx=np.maximum(X.std(0), 1e-6).astype(np.float64), mr=R.mean(0), sr=np.maximum(R.std(0), 1e-6))


class _Data:
    """The changes grouped by bench length n and number in k, in batches of at most CHUNK."""

    def __init__(self, events: list[K.Event], sc: dict):
        self.n = len(events); self.groups = []; by: dict = {}
        for q, e in enumerate(events):
            if e.r is None:
                raise ValueError("the networks need the chart inputs of the changes (change.game_events with net=True)")
            by.setdefault((len(e.came_in), int(e.came_in.sum())), []).append(q)
        for (n, k), qs in sorted(by.items()):
            Z = E.subsets(n, k); at = {tuple(np.flatnonzero(z).tolist()): i for i, z in enumerate(Z)}
            for a in range(0, len(qs), CHUNK):
                es = [events[q] for q in qs[a:a + CHUNK]]; X = np.stack([e.base for e in es]).astype(np.float64)
                g = dict(Z=Z, places=np.array(qs[a:a + CHUNK]), X=X, R=np.stack([np.r_[1.0, e.regimes.astype(float)] for e in es]),
                         y=np.array([at[tuple(np.flatnonzero(e.came_in).tolist())] for e in es]), xt=(X - sc["mx"]) / sc["sx"],
                         r=(np.stack([e.r for e in es]) - sc["mr"]) / sc["sr"], ro=(np.stack([e.r_out for e in es]) - sc["mr"]) / sc["sr"],
                         qh=np.stack([e.history_out for e in es]).astype(np.float64))
                g["Q"] = K.together(Z, np.stack([e.pairs for e in es]).astype(np.float64)) if k > 1 else None
                self.groups.append(g)


def _forward(t, g):
    """(utilities (E, sets), what the gradient needs)."""
    nb, nr = len(K.BASE), len(K.REGIMES); lin = t["lin"]; R, X = g["R"], g["X"]
    Wl = lin[:K._NP].reshape(1 + nr, nb); V = lin[K._NP:K._NQ].reshape(1 + nr, len(K.TOGETHER)); u = lin[K._NQ:]
    st = X[:, :, K._ST]; s = np.einsum("enf,ef->en", X, R @ Wl) + st * (X @ u)
    rho = np.broadcast_to(R[:, None, 1:], X.shape[:2] + (nr,)); Zp = np.concatenate([g["xt"], rho, g["r"]], -1)
    Hp = np.tanh(Zp @ t["W"] + t["b"]); s = s + Hp @ t["a"]
    p = g["r"].shape[-1]; P = t["P"]; nq = len(PAIR_HISTORY); RR = g["r"][:, :, None] * g["ro"][:, None]
    pre = ((g["r"] @ P[:p])[:, :, None] + (g["ro"] @ P[:p])[:, None] + RR @ P[p:2 * p] + g["qh"] @ P[2 * p:2 * p + nq]
           + (R[:, 1:] @ P[2 * p + nq:])[:, None, None] + t["e"])
    Hl = np.tanh(pre); s = s + (Hl @ t["c"]).sum(2)
    U = s @ g["Z"].T
    if g["Q"] is not None:
        U = U + np.einsum("ecf,ef->ec", g["Q"], R @ V)
    return U, dict(Zp=Zp, Hp=Hp, Hl=Hl, RR=RR, st=st)


def objective(theta, data: _Data, ridge: np.ndarray, penalty: float) -> tuple[float, np.ndarray]:
    """The mean log loss of the sets that came in, plus the ridge on the linear weights and the penalty on the networks', and its gradient."""
    t = _unpack(theta); nb, nr = len(K.BASE), len(K.REGIMES); f = 0.0; grad = {k: np.zeros_like(v) for k, v in t.items()}
    gl = grad["lin"]; p = len(chart_names()); nq = len(PAIR_HISTORY)
    for g in data.groups:
        U, c = _forward(t, g); lz = np.logaddexp.reduce(U, axis=1); i = np.arange(len(g["y"])); f += float((lz - U[i, g["y"]]).sum())
        G = np.exp(U - lz[:, None]); G[i, g["y"]] -= 1.0; gs = G @ g["Z"]; R, X = g["R"], g["X"]
        gl[:K._NP] += (R.T @ np.einsum("en,enf->ef", gs, X)).ravel(); gl[K._NQ:] += np.einsum("en,enf->f", gs * c["st"], X)
        if g["Q"] is not None:
            gl[K._NP:K._NQ] += (R.T @ np.einsum("ecf,ec->ef", g["Q"], G)).ravel()
        grad["a"] += np.einsum("en,enh->h", gs, c["Hp"]); dp = gs[..., None] * t["a"] * (1 - c["Hp"] ** 2)
        grad["W"] += c["Zp"].reshape(-1, c["Zp"].shape[-1]).T @ dp.reshape(-1, dp.shape[-1]); grad["b"] += dp.sum((0, 1))
        grad["c"] += np.einsum("en,enkh->h", gs, c["Hl"]); dl = gs[..., None, None] * t["c"] * (1 - c["Hl"] ** 2); h = dl.shape[-1]
        dP = grad["P"]
        dP[:p] += np.einsum("enf,enh->fh", g["r"], dl.sum(2)) + np.einsum("ekf,ekh->fh", g["ro"], dl.sum(1))
        dP[p:2 * p] += c["RR"].reshape(-1, p).T @ dl.reshape(-1, h)
        dP[2 * p:2 * p + nq] += g["qh"].reshape(-1, nq).T @ dl.reshape(-1, h)
        dP[2 * p + nq:] += R[:, 1:].T @ dl.sum((1, 2)); grad["e"] += dl.sum((0, 1, 2))
    out = np.concatenate([grad[k].ravel() for k in t]) / data.n
    w = np.concatenate([ridge] + [np.full(int(np.prod(s)), penalty) for s in _shapes().values()])
    return f / data.n + 0.5 * float((w * theta) @ theta), out + w * theta


def start(law: K.Change, seed: int = 0) -> np.ndarray:
    """The linear law's weights, then the networks': W and P drawn with ``seed`` (normal, sd 1 / sqrt(fan-in)), the rest zero."""
    rng = np.random.default_rng(seed); parts = [law.weights]
    for name, s in _shapes().items():
        parts.append(rng.normal(0.0, 1.0 / np.sqrt(s[0]), s).ravel() if name in ("W", "P") else np.zeros(s).ravel())
    return np.concatenate(parts)


def fit(events: list[K.Event], law: K.Change, penalty: float = PENALTY, steps: int = STEPS, chart: str | None = None) -> K.Change:
    """The law with its linear weights refitted and the networks beside them, from ``law`` (fitted to ``events``). ``chart``: the
    chart version whose walk counted the inputs, recorded with the networks."""
    from scipy.optimize import minimize
    sc = scale(events); data = _Data(events, sc)
    res = minimize(objective, start(law), args=(data, K.ridge_vector(law.report.get("ridge", K.RIDGE)), penalty), jac=True, method=E.SOLVER,
                   options=dict(maxiter=int(steps)))
    t = _unpack(res.x)
    report = dict(n_events=len(events), mean_loss=float(res.fun), converged=bool(res.success), steps=int(res.nit), maxiter=int(steps), message=str(res.message),
                  penalty=penalty, start=dict(law.report), chart=chart)
    net = ChangeNet(sc["mx"], sc["sx"], sc["mr"], sc["sr"], t["W"].copy(), t["b"].copy(), t["a"].copy(), t["P"].copy(), t["e"].copy(), t["c"].copy(),
                    dict(penalty=penalty, steps=int(res.nit), converged=bool(res.success)))
    return K.Change(t["lin"].copy(), dict(law.constants), law.dnp_reason_out, report, net)


def score(law: K.Change, events: list[K.Event]) -> dict[str, np.ndarray]:
    """As ``change.score``, for a law with networks."""
    n = law.net; sc = dict(mx=n.mx, sx=n.sx, mr=n.mr, sr=n.sr); data = _Data(events, sc); loss, right = np.zeros(len(events)), np.zeros(len(events), bool)
    t = dict(lin=law.weights, W=n.W, b=n.b, a=n.a, P=n.P, e=n.e, c=n.c)
    for g in data.groups:
        U, _ = _forward(t, g); lz = np.logaddexp.reduce(U, axis=1); i = np.arange(len(g["y"]))
        loss[g["places"]] = lz - U[i, g["y"]]; right[g["places"]] = U.argmax(1) == g["y"]
    return dict(loss=loss, right=right)

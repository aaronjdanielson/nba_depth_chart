"""A learned energy beside the chart's linear one: a player network and a pair network (``docs/literature_ideas.md``, idea 7, N2).

    u(F) = the chart's linear energy  +  sum over j in F of a . tanh(W h_j + b)
                                       +  sum over pairs i < j in F of c . tanh(P [h_i + h_j, h_i * h_j, q_ij] + e)

h_j = (x_j - mean) / scale, with x_j player j's inputs ``INPUTS``: his priority inputs (``chart.PRIORITY``), his vacancy inputs
(``replacement.VACANCY``, with tonight's available players) and his roles (the five positions as 0/1 and the scaled height,
``games.Listings.role``), in that order; mean and scale are those of the fitted openings' available players. q_ij is the pair's own
history (``replacement.PAIR_HISTORY``, from ``replacement.pair_inputs``), unscaled. The player network's part is added to the
player's score (``Chart.scores``), the pair network's to each five's energy (``Chart.log_probs``).

Fitted by exact penalised maximum likelihood over every five, as ``chart.fit``, from a fitted chart: the linear weights start at
the chart's, the networks' output weights at zero and their other weights are drawn with seed 0 (normal, sd 1 / sqrt(fan-in)). The
linear weights carry the chart's ridge, the networks' weights ``PENALTY``; the solver stops at ``STEPS`` steps, the form chosen
and confirmed (it had not converged there). An ensemble (``chart.Chart.members``, idea 10) holds several such fits whose
networks were drawn with seeds 0, 1, ...

A network may also read each player's window (``history.window``; ``docs/literature_ideas.md``, ideas 12 and 12b): his part in the
team's last ten games, through one layer,

    g_j = tanh(U s_j + f),        s_j his window's entries, the oldest game first (``history.WINDOW_ENTRIES`` for each game),

and the pair network's unit then reads [g_i + g_j, g_i * g_j] as well, through weights ``Pe``:

    c . tanh(P [h_i + h_j, h_i * h_j, q_ij] + Pe [g_i + g_j, g_i * g_j] + e).

``fit_window`` fits it from a chart with a network: every weight starts at that chart's, ``Pe`` and ``f`` at zero and ``U`` drawn with
the seed, so the fit starts at that chart's own law. The new weights carry ``WINDOW_PENALTY``, the others their penalties as before."""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from nba_depth_chart.games import POSITIONS
from nba_depth_chart.history import WINDOW, WINDOW_ENTRIES
from nba_depth_chart.replacement import PAIR_HISTORY, VACANCY

ROLES = [*POSITIONS, "height"]
PLAYER_HIDDEN, PAIR_HIDDEN, PENALTY, STEPS = 16, 8, 1e-2, 3000
CELLS = 1_500_000                                   # fives times openings in one batch of the fit
WINDOW_HIDDEN, WINDOW_PENALTY = 8, 1e-2             # the window's units; the penalty on its weights (U, f, Pe), chosen on 2022-23


def names() -> list[str]:
    from nba_depth_chart.chart import PRIORITY
    return [*PRIORITY, *VACANCY, *ROLES]


@lru_cache(maxsize=32)
def incidence(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(the pairs i < j of n players; (C(n, 5), pairs) 1 where the pair is in the five, the fives in the order of ``chart.fives``)"""
    from nba_depth_chart.chart import five_pairs
    i, j = np.triu_indices(n, 1); at = {(a, b): q for q, (a, b) in enumerate(zip(i, j))}; fi, fj = five_pairs(n)
    M = np.zeros((len(fi), len(i)), np.float32)
    for k in range(10):
        M[np.arange(len(fi)), [at[(a, b)] for a, b in zip(fi[:, k], fj[:, k])]] = 1.0
    return i, j, M


@lru_cache(maxsize=32)
def _ends(n: int) -> tuple[np.ndarray, np.ndarray]:
    """((n, pairs), (n, pairs)) 1 where the player is the first, and the second, of the pair (``incidence``)."""
    i, j, _ = incidence(n); A, B = np.zeros((n, len(i))), np.zeros((n, len(i))); A[i, np.arange(len(i))] = 1.0; B[j, np.arange(len(i))] = 1.0
    return A, B


@dataclass
class Net:
    mean: np.ndarray; scale: np.ndarray                 # (len(INPUTS),)
    W: np.ndarray; b: np.ndarray; a: np.ndarray         # the player network: (inputs, PLAYER_HIDDEN), (PLAYER_HIDDEN,), (PLAYER_HIDDEN,)
    P: np.ndarray; e: np.ndarray; c: np.ndarray         # the pair network: (2 inputs + len(PAIR_HISTORY), PAIR_HIDDEN), (PAIR_HIDDEN,), (PAIR_HIDDEN,)
    report: dict = field(default_factory=dict)
    U: np.ndarray | None = None                         # the window, when the network reads one: (WINDOW * len(WINDOW_ENTRIES), WINDOW_HIDDEN),
    f: np.ndarray | None = None                         # (WINDOW_HIDDEN,),
    Pe: np.ndarray | None = None                        # and into the pair network's units, (2 * WINDOW_HIDDEN, PAIR_HIDDEN)

    @property
    def window(self) -> bool:
        """Whether the pair network reads each player's window (``history.window``)."""
        return self.U is not None

    def encode(self, s: np.ndarray) -> np.ndarray:
        """(m, WINDOW_HIDDEN) g_j of each player's window s (m, WINDOW, len(WINDOW_ENTRIES))."""
        return np.tanh(np.asarray(s, np.float64).reshape(len(s), -1) @ self.U + self.f)

    def h(self, x: np.ndarray) -> np.ndarray:
        return (np.asarray(x, np.float64) - self.mean) / self.scale

    def player(self, x: np.ndarray) -> np.ndarray:
        """(m,) the player network's part of each player's score; x (m, len(INPUTS)) unscaled."""
        return np.tanh(self.h(x) @ self.W + self.b) @ self.a

    def pair(self, x: np.ndarray, q: np.ndarray, s: np.ndarray | None = None) -> np.ndarray:
        """(m, m) the pair network's part of each pair's energy, symmetric, zero on the diagonal; q (m, m, len(PAIR_HISTORY)); s (m,
        WINDOW, len(WINDOW_ENTRIES)) the players' windows, which a network with a window needs."""
        h = self.h(x); i, j = np.triu_indices(len(h), 1); out = np.zeros((len(h), len(h)))
        pre = np.concatenate([h[i] + h[j], h[i] * h[j], np.asarray(q)[i, j]], 1) @ self.P + self.e
        if self.window:
            if s is None:
                raise ValueError("a network with a window needs the players' windows (history.window)")
            g = self.encode(s); pre = pre + np.concatenate([g[i] + g[j], g[i] * g[j]], 1) @ self.Pe
        v = np.tanh(pre) @ self.c
        out[i, j] = v; out[j, i] = v
        return out

    def to_dict(self) -> dict:
        d = dict(inputs=names(), pair_inputs=PAIR_HISTORY, mean=self.mean.tolist(), scale=self.scale.tolist(),
                 player=dict(W=self.W.tolist(), b=self.b.tolist(), a=self.a.tolist()), pair=dict(P=self.P.tolist(), e=self.e.tolist(), c=self.c.tolist()),
                 report=self.report)
        if self.window:
            d["window"] = dict(games=WINDOW, entries=WINDOW_ENTRIES, U=self.U.tolist(), f=self.f.tolist(), Pe=self.Pe.tolist())
        return d

    @staticmethod
    def from_dict(d: dict, where) -> "Net":
        """Refuses a network whose inputs are not this code's, in its order, or whose weights are not of the code's shapes."""
        if d.get("inputs") != names() or d.get("pair_inputs") != PAIR_HISTORY:
            raise ValueError(f"{where}: the network's inputs {d.get('inputs')}, {d.get('pair_inputs')} are not this code's {names()}, {PAIR_HISTORY}")
        n = len(names()); a = lambda x: np.array(x, dtype=np.float64)                                    # noqa: E731
        net = Net(a(d["mean"]), a(d["scale"]), a(d["player"]["W"]), a(d["player"]["b"]), a(d["player"]["a"]), a(d["pair"]["P"]), a(d["pair"]["e"]), a(d["pair"]["c"]),
                  d.get("report", {}))
        hp, hq = net.W.shape[-1] if net.W.ndim == 2 else -1, net.P.shape[-1] if net.P.ndim == 2 else -1
        want = dict(mean=(n,), scale=(n,), W=(n, hp), b=(hp,), a=(hp,), P=(2 * n + len(PAIR_HISTORY), hq), e=(hq,), c=(hq,))
        if "window" in d:
            w = d["window"]
            if w.get("games") != WINDOW or w.get("entries") != WINDOW_ENTRIES:
                raise ValueError(f"{where}: the window's games and entries {w.get('games')}, {w.get('entries')} are not this code's {WINDOW}, {WINDOW_ENTRIES}")
            net.U, net.f, net.Pe = a(w["U"]), a(w["f"]), a(w["Pe"]); hw = net.U.shape[-1] if net.U.ndim == 2 else -1
            want.update(U=(WINDOW * len(WINDOW_ENTRIES), hw), f=(hw,), Pe=(2 * hw, hq))
        bad = [k for k, s in want.items() if getattr(net, k).shape != s or not np.isfinite(getattr(net, k)).all()]
        if bad or (net.scale <= 0).any():
            raise ValueError(f"{where}: the network's {bad or ['scale']} are not of the code's form")
        return net


def opening_inputs(o) -> np.ndarray:
    """(n, len(INPUTS)) an opening's x, over its available players."""
    return np.concatenate([o.prior, o.vacancy, o.roles], 1)


# The fit. theta holds, in order: the linear weights on the players' inputs (priority, vacancy, opponent), those on the five's
# (the pair inputs, then the five's), then W, b, a, P, e, c; and with a window, then Pe, U, f.

NEW = ("Pe", "U", "f")                              # the window's weights


def _shapes(d: int, k: int, p: int, window: bool = False) -> dict:
    sh = dict(wl=(d,), wc=(k,), W=(p, PLAYER_HIDDEN), b=(PLAYER_HIDDEN,), a=(PLAYER_HIDDEN,), P=(2 * p + len(PAIR_HISTORY), PAIR_HIDDEN), e=(PAIR_HIDDEN,),
              c=(PAIR_HIDDEN,))
    if window:
        sh.update(Pe=(2 * WINDOW_HIDDEN, PAIR_HIDDEN), U=(WINDOW * len(WINDOW_ENTRIES), WINDOW_HIDDEN), f=(WINDOW_HIDDEN,))
    return sh


def _unpack(theta, sh):
    out, a = {}, 0
    for name, s in sh.items():
        m = int(np.prod(s)); out[name] = theta[a:a + m].reshape(s); a += m
    return out


def _sum2(a, b):
    """sum over the leading axes of a[..., i] * b[..., h]: (i, h), as one matrix product"""
    return a.reshape(-1, a.shape[-1]).T @ b.reshape(-1, b.shape[-1])


class _Data:
    """The openings grouped by how many players were available, as ``chart.fit`` groups them."""

    def __init__(self, ops, mean_build, mu=None, sd=None, window: bool = False):
        from nba_depth_chart import chart as C
        self.n = len(ops); self.groups = []; by: dict = {}
        H = np.concatenate([opening_inputs(o) for o in ops]); self.mu = H.mean(0) if mu is None else mu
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
            Hn = (np.stack([opening_inputs(o) for o in os]) - self.mu) / self.sd
            i, j, _ = incidence(n); Pr = np.stack([o.pair[i, j] for o in os])
            S = np.stack([o.window for o in os]).reshape(len(os), n, -1) if window else None     # each player's window, its games one after another
            self.groups.append((Z, X, K, y, Hn, Pr, S))
        self.d, self.k, self.p = self.groups[0][1].shape[-1], self.groups[0][2].shape[-1], self.groups[0][4].shape[-1]

    def batches(self):
        for Z, X, K, y, Hn, Pr, S in self.groups:
            b = max(1, CELLS // len(Z))
            for a in range(0, len(y), b):
                yield Z, X[a:a + b], K[a:a + b], y[a:a + b], Hn[a:a + b], Pr[a:a + b], None if S is None else S[a:a + b]


def _forward(t, Z, X, K, Hn, Pr, y=None, S=None):
    """Energies u (b, C); given the observed fives y, also the summed log loss and its gradient. S: the windows (b, n, entries), with
    the window's weights in t."""
    A = np.tanh(Hn @ t["W"] + t["b"]); s = X @ t["wl"] + A @ t["a"]; u = s @ Z.T + (K @ t["wc"].astype(np.float32))
    i, j, M = incidence(Z.shape[1]); Q = np.concatenate([Hn[:, i] + Hn[:, j], Hn[:, i] * Hn[:, j], Pr], -1); pre = Q @ t["P"] + t["e"]
    if S is not None:
        G = np.tanh(S @ t["U"] + t["f"]); Q2 = np.concatenate([G[:, i] + G[:, j], G[:, i] * G[:, j]], -1); pre = pre + Q2 @ t["Pe"]
    B = np.tanh(pre); u = u + (B @ t["c"]) @ M.T
    if y is None:
        return u, None, None
    q = np.arange(len(y)); top = u.max(1, keepdims=True); ex = np.exp(u - top); sm = ex.sum(1, keepdims=True)
    loss = float((top[:, 0] + np.log(sm[:, 0]) - u[q, y]).sum()); r = ex / sm; r[q, y] -= 1.0; g = {}
    gs = r @ Z; g["wl"] = _sum2(gs[..., None], X)[0]; g["wc"] = (r.astype(np.float32)[:, None, :] @ K).sum((0, 1)).astype(np.float64)
    g["a"] = _sum2(gs[..., None], A)[0]; dp = gs[..., None] * t["a"] * (1 - A * A); g["W"] = _sum2(Hn, dp); g["b"] = dp.sum((0, 1))
    gp = r @ M; g["c"] = _sum2(gp[..., None], B)[0]; dq = gp[..., None] * t["c"] * (1 - B * B); g["P"] = _sum2(Q, dq); g["e"] = dq.sum((0, 1))
    if S is not None:
        h = G.shape[-1]; g["Pe"] = _sum2(Q2, dq); d2 = dq @ t["Pe"].T; ds, dp = d2[..., :h], d2[..., h:]; first, second = _ends(Z.shape[1])
        dz = (first @ (ds + dp * G[:, j]) + second @ (ds + dp * G[:, i])) * (1 - G * G); g["U"] = _sum2(S, dz); g["f"] = dz.sum((0, 1))
    return u, loss, g


def objective(theta, data: _Data, sh: dict, penalty: float, ridge: float, window_penalty: float = WINDOW_PENALTY) -> tuple[float, np.ndarray]:
    """The mean log loss with the penalties, and its exact gradient."""
    t = _unpack(theta, sh); tot = 0.0; grad = {n: np.zeros(s) for n, s in sh.items()}
    for Z, X, K, y, Hn, Pr, S in data.batches():
        _, loss, g = _forward(t, Z, X, K, Hn, Pr, y, S); tot += loss
        for n in g:
            grad[n] += g[n]
    tot /= data.n; out = []
    for n in sh:
        w = ridge if n in ("wl", "wc") else window_penalty if n in NEW else penalty
        tot += 0.5 * w * float((t[n] ** 2).sum()); out.append((grad[n] / data.n + w * t[n]).ravel())
    return tot, np.concatenate(out)


def start(sh: dict, chart, seed: int = 0) -> np.ndarray:
    """theta at the start: the chart's linear weights, the networks' drawn with ``seed`` (0 for the chart's own network), their output
    weights zero."""
    rng = np.random.default_rng(seed); t = {n: rng.normal(0, 1 / np.sqrt(s[0]), s) if n in ("W", "P") else np.zeros(s) for n, s in sh.items()}
    t["wl"][:] = np.r_[chart.priority, chart.vacancy, chart.opponent]; t["wc"][:] = np.r_[chart.pair, chart.five]
    return np.concatenate([t[n].ravel() for n in sh])


def fit(ops: list, chart, penalty: float = PENALTY, steps: int = STEPS, ridge: float | None = None, seed: int = 0):
    """The chart with its linear weights refitted and the networks beside them, from ``chart`` (fitted to ``ops`` with every input);
    the networks' weights drawn with ``seed`` (a member of an ensemble, ``chart.Chart.members``, has its own)."""
    from scipy.optimize import minimize

    from nba_depth_chart import chart as C
    if (len(chart.priority), len(chart.vacancy), len(chart.pair), len(chart.five)) != (len(C.PRIORITY), len(VACANCY), len(C.PAIR), len(C.FIVE)):
        raise ValueError("the network is fitted beside a chart with every input")
    ridge = C.RIDGE if ridge is None else ridge; data = _Data(ops, chart.opponent_mean); sh = _shapes(data.d, data.k, data.p)
    res = minimize(objective, start(sh, chart, seed), args=(data, sh, penalty, ridge), jac=True, method=C.SOLVER, options=dict(C.SOLVER_OPTIONS, maxiter=int(steps)))
    t = _unpack(res.x, sh); np_, nv = len(C.PRIORITY), len(VACANCY); nq = len(C.PAIR)
    report = dict(n_openings=len(ops), mean_loss=float(res.fun), converged=bool(res.success), steps=int(res.nit), maxiter=int(steps), message=str(res.message),
                  penalty=penalty, start=dict(chart.report), **({"seed": seed} if seed else {}))
    net = Net(data.mu, data.sd, t["W"].copy(), t["b"].copy(), t["a"].copy(), t["P"].copy(), t["e"].copy(), t["c"].copy(), dict(penalty=penalty, steps=int(res.nit), **({"seed": seed} if seed else {})))
    wl, wc = t["wl"], t["wc"]
    return C.Chart(wl[:np_].copy(), wl[np_:np_ + nv].copy(), wl[np_ + nv:].copy(), wc[:nq].copy(), chart.opponent_mean, report, chart.dnp_reason_out, wc[nq:].copy(),
                   dict(chart.constants), net)


def window_start(sh: dict, chart, seed: int = 0) -> np.ndarray:
    """theta at the start of ``fit_window``: the chart's weights, then ``Pe`` zero, ``U`` drawn with ``seed``, ``f`` zero."""
    n = chart.net; rng = np.random.default_rng(seed)
    t = dict(wl=np.r_[chart.priority, chart.vacancy, chart.opponent], wc=np.r_[chart.pair, chart.five], W=n.W, b=n.b, a=n.a, P=n.P, e=n.e, c=n.c,
             Pe=np.zeros(sh["Pe"]), U=rng.normal(0, 1 / np.sqrt(sh["U"][0]), sh["U"]), f=np.zeros(sh["f"]))
    return np.concatenate([np.asarray(t[k], np.float64).ravel() for k in sh])


def window_chart(theta: np.ndarray, sh: dict, chart, report: dict | None = None, net_report: dict | None = None):
    """The chart of the weights ``theta`` (``window_start``'s order), with ``chart``'s numbers and the scaling of its network's inputs."""
    from nba_depth_chart import chart as C
    t = _unpack(np.asarray(theta, np.float64), sh); np_, nv = len(C.PRIORITY), len(VACANCY); nq = len(C.PAIR); n = chart.net; wl, wc = t["wl"], t["wc"]
    net = Net(n.mean.copy(), n.scale.copy(), t["W"].copy(), t["b"].copy(), t["a"].copy(), t["P"].copy(), t["e"].copy(), t["c"].copy(), dict(net_report or {}),
              t["U"].copy(), t["f"].copy(), t["Pe"].copy())
    return C.Chart(wl[:np_].copy(), wl[np_:np_ + nv].copy(), wl[np_ + nv:].copy(), wc[:nq].copy(), chart.opponent_mean, dict(report or {}), chart.dnp_reason_out, wc[nq:].copy(),
                   dict(chart.constants), net)


def fit_window(ops: list, chart, seed: int = 0, penalty: float = PENALTY, window_penalty: float = WINDOW_PENALTY, steps: int = STEPS, ridge: float | None = None):
    """``chart`` (one with a network, fitted to ``ops``) with a window beside its pair network, every weight fitted onward from
    the chart's: ``Pe`` and ``f`` start at zero and ``U`` is drawn with ``seed`` (normal, sd 1 / sqrt(fan-in)), so the fit starts at the
    chart's own law. The networks' inputs keep the chart's mean and scale. ``ops`` need their windows (``chart.openings``)."""
    from scipy.optimize import minimize

    from nba_depth_chart import chart as C
    if chart.net is None or chart.net.window or chart.members:
        raise ValueError("the window is fitted from one chart with a network and no window")
    if any(o.window is None for o in ops):
        raise ValueError("the openings have no windows")
    ridge = C.RIDGE if ridge is None else ridge
    data = _Data(ops, chart.opponent_mean, chart.net.mean, chart.net.scale, window=True); sh = _shapes(data.d, data.k, data.p, window=True)
    res = minimize(objective, window_start(sh, chart, seed), args=(data, sh, penalty, ridge, window_penalty), jac=True, method=C.SOLVER,
                   options=dict(C.SOLVER_OPTIONS, maxiter=int(steps)))
    report = dict(n_openings=len(ops), mean_loss=float(res.fun), converged=bool(res.success), steps=int(res.nit), maxiter=int(steps), message=str(res.message),
                  penalty=penalty, window_penalty=window_penalty, start=dict(chart.report), **({"seed": seed} if seed else {}))
    return window_chart(res.x, sh, chart, report, dict(penalty=penalty, window_penalty=window_penalty, steps=int(res.nit), **({"seed": seed} if seed else {})))

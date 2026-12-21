"""The depth chart: a probability for every five of the available players to start.

    P(S | A) = exp u(S) / sum over fives B of A of exp u(B)
    u(S)     = sum over i in S of [priority_i + vacancy_i(A) + opponent_i]  +  sum over pairs in S of competition_ij

    priority     what a player's own record says (``history.FEATURES``), the same whoever else is available: how often and how
                 long he has played and started, and how well he has played of late
    vacancy      who steps in: replacement history with the starters missing tonight, who stands behind them, what the team did
                 in earlier games like tonight's, and a starter's first game back (``replacement.py``)
    opponent     guard, big and height against the opponent's projected starters
    competition  two players of one position, two bigs, two guards; and from the two players' own history: how far one stands
                 behind the other on the depth chart, how alike and apart they are, how much they play together

Only available players can start, so the fit and tonight's forecast use the available set A; on the whole roster the same
law gives the five a team would start with everyone available. Fitted by exact maximum likelihood over all fives.

A chart fitted before an input existed has no weight for it: its lists of names are the leading part of this code's, and it
gives the law it gave then. Every priority input after the first eleven is made from one feature, added with it at the end of
``FEATURES``: a chart with k priority inputs uses the first k features."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache
from itertools import combinations
from pathlib import Path

import numpy as np

from nba_depth_chart.history import FEATURES
from nba_depth_chart.replacement import CONSTANTS, PAIR_HISTORY, VACANCY, pair_inputs, vacancy_inputs

CLOCK = ["start_long_logit", "start_short", "minutes_long_48", "played_long", "returning", "new_team", "prev_started", "local_rate",
         "local_rate_x_games", "started_last2", "minutes_short_48"]          # the player's and the team's clocks: every chart has them
PLAY = ["game_score_short_10", "plus_minus_long_10", "plus_minus_short_10"]   # recent play, a tenth of the feature
PRIORITY = CLOCK + PLAY
PAIR_ROLES = ["same_position", "two_bigs", "two_guards"]                     # counted from the listed positions
PAIR = PAIR_ROLES + PAIR_HISTORY                                             # then the pair's own history
OPPONENT = ["guard_x_guards", "big_x_bigs", "height_x_height"]
RIDGE = 1e-2
SOLVER, SOLVER_OPTIONS = "L-BFGS-B", dict(maxiter=500, ftol=1e-13, gtol=1e-8)     # scipy.optimize.minimize, from zero, with the exact gradient
MAX_ROSTER = 22                                 # a longer list is cut to the best 22 before every five is enumerated
_F = {f: k for k, f in enumerate(FEATURES)}


def priority_inputs(feats: np.ndarray) -> np.ndarray:
    """(m, len(PRIORITY)) from the raw features."""
    f = np.asarray(feats, dtype=np.float64); p = np.clip(f[:, _F["start_long"]], 0.01, 0.99)
    return np.stack([np.log(p / (1 - p)), f[:, _F["start_short"]], f[:, _F["minutes_long"]] / 48.0, f[:, _F["played_long"]], f[:, _F["returning"]],
                     f[:, _F["new_team"]], f[:, _F["prev_started"]], f[:, _F["local_rate"]],
                     f[:, _F["local_rate"]] * np.minimum(f[:, _F["local_games"]], 10.0) / 10.0, f[:, _F["started_last2"]],
                     f[:, _F["minutes_short"]] / 48.0, f[:, _F["game_score_short"]] / 10, f[:, _F["plus_minus_long"]] / 10, f[:, _F["plus_minus_short"]] / 10], axis=1)


def build(roles: np.ndarray) -> np.ndarray:
    """(m, 3) guard, big, height."""
    return np.stack([roles[:, 0] + roles[:, 1], roles[:, 3] + roles[:, 4], roles[:, 5]], axis=1)


def projected_build(feats: np.ndarray, roles: np.ndarray, available: np.ndarray) -> np.ndarray:
    """(3,) guards, bigs and height of a team's projected starters, per player: available players weighted by their start rate."""
    w = feats[available, _F["start_long"]]; w = w / w.sum() if w.sum() > 1e-6 else np.full(int(available.sum()), 1 / max(available.sum(), 1))
    return w @ build(roles[available])


@lru_cache(maxsize=32)
def fives(n: int) -> np.ndarray:
    """(C(n, 5), n) every five of n players as 0/1."""
    c = np.array(list(combinations(range(n), 5)), dtype=int).reshape(-1, 5); Z = np.zeros((len(c), n)); np.put_along_axis(Z, c, 1.0, axis=1)
    return Z


@lru_cache(maxsize=32)
def five_pairs(n: int) -> tuple[np.ndarray, np.ndarray]:
    """((C, 10), (C, 10)) the two members of each of the ten pairs of every five, in the order of ``fives``."""
    c = np.array(list(combinations(range(n), 5)), dtype=int).reshape(-1, 5); a, b = np.array(list(combinations(range(5), 2))).T
    return c[:, a], c[:, b]


def competition(Z: np.ndarray, roles: np.ndarray) -> np.ndarray:
    """(..., C, 3) number of pairs in each five that share a position, are both big, are both guards; roles (..., n, 6)."""
    n_pos = Z @ roles[..., :5]; b = build_counts(n_pos); pairs = lambda k: 0.5 * k * (k - 1)                                  # noqa: E731
    return np.stack([pairs(n_pos).sum(-1), pairs(b[1]), pairs(b[0])], axis=-1)


def pair_sums(W: np.ndarray) -> np.ndarray:
    """(C, k) the sum over the ten pairs of each five of W, (n, n, k) symmetric."""
    i, j = five_pairs(len(W))
    return W[i, j].sum(1)


def build_counts(n_pos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return n_pos[..., 0] + n_pos[..., 1], n_pos[..., 3] + n_pos[..., 4]


@dataclass
class Chart:
    priority: np.ndarray
    vacancy: np.ndarray
    opponent: np.ndarray
    pair: np.ndarray
    opponent_mean: np.ndarray
    report: dict = field(default_factory=dict)

    @property
    def pair_history(self) -> bool:
        """Whether the chart has weights for the pair's own history; one fitted before those inputs has not."""
        return len(self.pair) > len(PAIR_ROLES)

    @property
    def features(self) -> list[str]:
        """The features its priority inputs are made from."""
        return FEATURES[:len(self.priority)]

    def scores(self, feats, roles, pairs, available, opponent_build=None, members=None, past=None) -> np.ndarray:
        """(m,) a player's part of u for tonight's available set. ``members``, ``past``: the row's, for the earlier games like tonight's
        and a starter's first game back."""
        v = vacancy_inputs(feats, roles, pairs, available, members, past)
        s = priority_inputs(feats)[:, :len(self.priority)] @ self.priority + v[:, :len(self.vacancy)] @ self.vacancy
        if opponent_build is not None:
            s = s + build(roles) @ (self.opponent * (np.asarray(opponent_build) - self.opponent_mean))
        return s

    def log_probs(self, scores, roles, among=None, pair=None) -> tuple[np.ndarray, np.ndarray]:
        """(log P of every five, (C, m) the fives) among the players ``among`` (bool; default everyone). ``pair``: (m, m,
        len(PAIR_HISTORY)) from ``replacement.pair_inputs``; without it the pair's own history counts for nothing."""
        ix = np.flatnonzero(np.ones(len(scores), bool) if among is None else among)
        if len(ix) > MAX_ROSTER:
            ix = np.sort(ix[np.argsort(-scores[ix])[:MAX_ROSTER]])
        Z = fives(len(ix)); k = len(PAIR_ROLES); u = Z @ scores[ix] + competition(Z, roles[ix]) @ self.pair[:k]
        if pair is not None and self.pair_history:
            u = u + pair_sums(np.asarray(pair)[np.ix_(ix, ix)])[:, :len(self.pair) - k] @ self.pair[k:]
        full = np.zeros((len(Z), len(scores))); full[:, ix] = Z
        return u - np.logaddexp.reduce(u), full

    def save(self, path: Path) -> None:
        d = dict(priority=dict(zip(PRIORITY, self.priority.tolist())), vacancy=dict(zip(VACANCY, self.vacancy.tolist())),
                 opponent=dict(zip(OPPONENT, self.opponent.tolist())), pair=dict(zip(PAIR, self.pair.tolist())),
                 opponent_mean=self.opponent_mean.tolist(), constants=CONSTANTS, report=self.report)
        Path(path).write_text(json.dumps(d, indent=1))

    @staticmethod
    def load(path: Path) -> "Chart":
        """Refuses weights this code cannot score with: names that differ from its own, or a constant fitted with another
        value than this code's. The priority, vacancy and pair inputs of an earlier chart may stop short of this code's (a leading
        part of them, in order): the inputs added since are then left out."""
        d = json.loads(Path(path).read_text())
        for part, names, least in (("priority", PRIORITY, len(CLOCK)), ("vacancy", VACANCY, 0), ("opponent", OPPONENT, len(OPPONENT)), ("pair", PAIR, len(PAIR_ROLES))):
            have = list(d[part])
            if have != names[:len(have)] or len(have) < least:
                raise ValueError(f"{path}: {part} inputs {have} are not this code's {names}")
        other = {k: v for k, v in d.get("constants", {}).items() if k not in CONSTANTS or CONSTANTS[k] != v}
        if other:
            raise ValueError(f"{path}: fitted with the constants {other}, this code has {({k: CONSTANTS.get(k) for k in other})}")
        return Chart(*(np.array(list(d[k].values())) for k in ("priority", "vacancy", "opponent", "pair")), np.array(d["opponent_mean"]), d.get("report", {}))


@dataclass
class Opening:
    """One observed opening: everything the likelihood needs, over the available players."""
    key: tuple; season: int; date: object
    prior: np.ndarray; vacancy: np.ndarray; roles: np.ndarray; feats: np.ndarray
    started: np.ndarray                         # (n,) bool
    own_build: np.ndarray; opponent: int
    opponent_build: np.ndarray | None = None
    pair: np.ndarray | None = None              # (n, n, len(PAIR_HISTORY))


def openings(rows) -> list[Opening]:
    """The fitted openings of a walk: complete games with five starters, each with its opponent's projected build."""
    out, builds = [], {}
    for r in rows:
        a = r.available; b = projected_build(r.feats, r.roles, a); builds[(r.game_id, r.team_id)] = b
        if r.started is None or int(r.started.sum()) != 5:
            continue
        v = vacancy_inputs(r.feats, r.roles, r.pairs, a, r.members, r.past)
        out.append(Opening((r.game_id, r.team_id), r.season, r.date, priority_inputs(r.feats)[a], v[a], r.roles[a], r.feats[a], r.started[a], b, r.opponent,
                           pair=pair_inputs(r.feats, r.roles, r.pairs)[np.ix_(a, a)]))
    for o in out:
        o.opponent_build = builds.get((o.key[0], o.opponent))
    return out


def fit(ops: list[Opening], vacancy: list[str] | None = None, ridge: float = RIDGE, priority: list[str] | None = None, pair: list[str] | None = None) -> Chart:
    """Exact penalised maximum likelihood. ``vacancy``, ``priority``, ``pair``: the inputs to use (default all); the others stay
    at zero. The three pair inputs counted from positions are always used."""
    from scipy.optimize import minimize
    use = [k for k, v in enumerate(VACANCY) if vacancy is None or v in vacancy]; own = [k for k, v in enumerate(PRIORITY) if priority is None or v in priority]
    two = [k for k, v in enumerate(PAIR_HISTORY) if pair is None or v in pair]
    mean = np.mean([o.own_build for o in ops], axis=0); groups = []; by_n: dict[int, list[Opening]] = {}
    for o in ops:
        by_n.setdefault(len(o.started), []).append(o)
    for n, os in sorted(by_n.items()):
        Z = fives(n); R = np.stack([o.roles for o in os]); opp = np.stack([np.zeros(3) if o.opponent_build is None else o.opponent_build - mean for o in os])
        X = np.concatenate([np.stack([o.prior for o in os])[..., own], np.stack([o.vacancy for o in os])[..., use],
                            np.stack([build(o.roles) for o in os]) * opp[:, None, :]], axis=-1)
        y = np.array([np.flatnonzero((Z == o.started).all(1))[0] for o in os])
        C = np.concatenate([competition(Z, R[a:a + 256]).astype(np.float32) for a in range(0, len(os), 256)])
        if two:
            C = np.concatenate([C, np.stack([pair_sums(o.pair[..., two]) for o in os]).astype(np.float32)], axis=-1)
        groups.append((Z, X, C, y))
    d = groups[0][1].shape[-1]; N = len(ops); nr = len(PAIR_ROLES)

    def objective(w):
        tot, grad = 0.5 * ridge * w @ w, ridge * w
        for Z, X, C, y in groups:
            for a in range(0, len(y), 512):
                x, c, t = X[a:a + 512], C[a:a + 512], y[a:a + 512]; i = np.arange(len(t))
                u = (x @ w[:d]) @ Z.T + c @ w[d:]; top = u.max(1, keepdims=True); e = np.exp(u - top); s = e.sum(1, keepdims=True)
                tot += float((top[:, 0] + np.log(s[:, 0]) - u[i, t]).sum()); r = e / s; r[i, t] -= 1.0
                grad[:d] += np.einsum("bn,bnd->d", r @ Z, x); grad[d:] += np.einsum("bc,bck->k", r, c)
        return tot / N, grad / N
    res = minimize(objective, np.zeros(d + nr + len(two)), jac=True, method=SOLVER, options=dict(SOLVER_OPTIONS))
    w = res.x; np_, nv = len(own), len(use); pri, vac, par = np.zeros(len(PRIORITY)), np.zeros(len(VACANCY)), np.zeros(len(PAIR))
    pri[own] = w[:np_]; vac[use] = w[np_:np_ + nv]; par[:nr] = w[d:d + nr]; par[[nr + k for k in two]] = w[d + nr:]
    return Chart(pri, vac, w[np_ + nv:d], par, mean, dict(n_openings=N, mean_loss=float(res.fun), converged=bool(res.success)))


def score(chart: Chart, ops: list[Opening]) -> dict[str, np.ndarray]:
    """Per opening: log loss, whether the most likely five is right, and starters of it that are right."""
    loss, exact, hit = [], [], []
    for o in ops:
        s = o.prior[:, :len(chart.priority)] @ chart.priority + o.vacancy[:, :len(chart.vacancy)] @ chart.vacancy
        if o.opponent_build is not None:
            s = s + build(o.roles) @ (chart.opponent * (o.opponent_build - chart.opponent_mean))
        lp, Z = chart.log_probs(s, o.roles, pair=o.pair); y = int(np.flatnonzero((Z == o.started).all(1))[0]); k = int(np.argmax(lp))
        loss.append(-lp[y]); exact.append(k == y); hit.append(Z[k] @ o.started)
    return dict(loss=np.array(loss), exact=np.array(exact, float), hit=np.array(hit))

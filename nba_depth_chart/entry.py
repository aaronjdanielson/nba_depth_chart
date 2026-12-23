"""Who comes in when a starter goes out: the entry law.

Starters leave the court for the first time in a game, alone or with others: the set Out leaves the five on court C. As many come in
from the bench B, the available players who did not start and are not on court. Over every set I of |Out| players of B,

    P(In = I | Out, C, A) = exp(sum_{j in I} s_j) / sum over sets I' of |Out| players of B of exp(sum_{j in I'} s_j)
    s_j = sum_{i in Out} leave_ij . w  +  sum_{c in C - Out} stay_jc . w  +  own_j . w

with inputs counted before the game by the walk of the chart they go with (its numbers, ``Chart.constants``):

    leave_ij  fill        log of the rate at which j has taken i's place when i went out and j was on the bench (``replacement.rates``)
              near        how close their listed positions are (``history.nearness``)
              apart       the share of j's time spent without i
              plays_less  log of the rate at which i has played longer than j
              edge        the counted depth edge from i to j: apart * fill * plays_more (``replacement.edges``)
    stay_jc   lift        j and c on court together more than their minutes alone would give (``replacement.pair_rates``)
              conflict    j and c alike in position and seldom on court together
              bigs        both bigs;  guards: both guards
    own_j     minutes_long_48, start_long_logit, played_long, minutes_short_48: j's long and short minutes a game / 48, long start
              rate (log-odds) and long share of games played, as the chart's priority inputs of those names

The chart says who starts; this says who comes in for whom once the game is on. Fitted by exact maximum likelihood over every set
that could have come in, with a small ridge. The events are every time a starter leaves the court for the first time in regulation,
but at the start of a period, with five on court before and after, as many coming in as leaving, all of them from the bench, and a
bench of at most ``MAX_BENCH``. New inputs go at the end of ``NAMES``; ``Entry.load`` refuses weights whose names differ."""
from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache
from itertools import combinations
from pathlib import Path

import numpy as np

from nba_depth_chart.games import PERIOD_S
from nba_depth_chart.history import FEATURES, nearness
from nba_depth_chart.replacement import CONSTANTS, _apart_edge, pair_rates, rates

LEAVE = ["fill", "near", "apart", "plays_less", "edge"]
STAY = ["lift", "conflict", "bigs", "guards"]
OWN = ["minutes_long_48", "start_long_logit", "played_long", "minutes_short_48"]
NAMES = LEAVE + STAY + OWN
RIDGE, FLOOR, MAX_BENCH = 1e-3, 1e-6, 13         # the ridge, the least rate a log is taken of, the longest bench fitted
SOLVER, SOLVER_OPTIONS = "L-BFGS-B", dict(maxiter=500)
_F = {f: k for k, f in enumerate(FEATURES)}


@dataclass
class Counted:
    """A team's inputs before a game, over its list: leave (m, m, len(LEAVE)) for i going out and j coming in, stay (m, m,
    len(STAY)) for j coming in while c stays on court (the same both ways), own (m, len(OWN))."""
    leave: np.ndarray; stay: np.ndarray; own: np.ndarray


def counted(feats: np.ndarray, roles: np.ndarray, pairs: np.ndarray, const: dict = CONSTANTS) -> Counted:
    """From a row's features, roles and pair counts (``history.Row``), with the numbers of its walk."""
    rt = rates(pairs, roles, const); apart, edge = _apart_edge(pairs, rt, const); pr = pair_rates(pairs, roles, const)
    big, guard = roles[:, 3] + roles[:, 4], roles[:, 0] + roles[:, 1]; p = np.clip(feats[:, _F["start_long"]], 0.01, 0.99)
    leave = np.stack([np.log(np.maximum(rt["fill"], FLOOR)), nearness(roles, const["near_step"]), apart, np.log(np.maximum(rt["plays_more"], FLOOR)), edge], axis=-1)
    stay = np.stack([pr["lift"], pr["conflict"], np.outer(big, big), np.outer(guard, guard)], axis=-1)
    own = np.stack([feats[:, _F["minutes_long"]] / 48, np.log(p / (1 - p)), feats[:, _F["played_long"]], feats[:, _F["minutes_short"]] / 48], axis=1)
    return Counted(leave, stay, own)


def inputs(c: Counted, out, stay, bench) -> np.ndarray:
    """(len(bench), len(NAMES)): each bench player's inputs when ``out`` leave and ``stay`` stay on court (places on the list)."""
    o, s, b = (np.asarray(x, dtype=int) for x in (out, stay, bench))
    return np.concatenate([c.leave[np.ix_(o, b)].sum(0), c.stay[np.ix_(b, s)].sum(1), c.own[b]], axis=1)


@lru_cache(maxsize=64)
def subsets(n: int, k: int) -> np.ndarray:
    """(C(n, k), n) every set of k of n players as 0/1, in the order of ``itertools.combinations``."""
    c = np.array(list(combinations(range(n), k)), dtype=int).reshape(-1, k); Z = np.zeros((len(c), n)); np.put_along_axis(Z, c, 1.0, axis=1)
    return Z


@dataclass
class Event:
    """Starters leaving the court for the first time: the bench's inputs, and who of the bench came in."""
    game_id: str; team_id: int; season: int
    x: np.ndarray                               # (len(bench), len(NAMES))
    came_in: np.ndarray                         # (len(bench),) bool


def game_events(row, game, const: dict = CONSTANTS, left_out: Counter | None = None) -> list[Event]:
    """The events of a played game: ``row`` is what was known before it (``history.Row``), ``game`` its rotation
    (``history.Game``). ``left_out``: counts the times a starter left for the first time and no event was made, by reason."""
    if not game.complete or game.packed is None or int(game.started.sum()) != 5:
        return []
    X = game.matrix(); started = game.started.astype(bool); free = game.available.astype(bool) & ~started; gone = np.zeros(len(started), bool)
    c, out = None, []
    for t in np.flatnonzero((X[1:] != X[:-1]).any(1)) + 1:
        before, after = X[t - 1], X[t]; left = before & ~after; first = left & started & ~gone; gone |= left & started
        if not first.any():
            continue
        came = ~before & after; bench = free & ~before
        why = ("a period begins" if t % PERIOD_S == 0 else "not five on court" if before.sum() != 5 or after.sum() != 5 else
               "a starter or an unavailable player came in" if (came & ~bench).any() else "not as many in as out" if came.sum() != left.sum() else
               "a bench too long" if bench.sum() > MAX_BENCH else None)
        if why:
            if left_out is not None:
                left_out[why] += 1
            continue
        c = c or counted(row.feats, row.roles, row.pairs, const); b = np.flatnonzero(bench)
        out.append(Event(row.game_id, row.team_id, row.season, inputs(c, np.flatnonzero(left), np.flatnonzero(before & after), b), came[b]))
    return out


def _groups(events: list[Event]) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """(every set that could have come in, inputs, the set that did) for the events of each bench length and number in."""
    by: dict = {}
    for e in events:
        by.setdefault((len(e.came_in), int(e.came_in.sum())), []).append(e)
    out = []
    for (n, k), es in sorted(by.items()):
        at = {s: q for q, s in enumerate(combinations(range(n), k))}
        out.append((subsets(n, k), np.stack([e.x for e in es]), np.array([at[tuple(np.flatnonzero(e.came_in).tolist())] for e in es])))
    return out


def _objective(w: np.ndarray, groups, n: int, ridge: float) -> tuple[float, np.ndarray]:
    f, g = 0.0, np.zeros_like(w)
    for Z, X, y in groups:
        u = (X @ w) @ Z.T; lz = np.logaddexp.reduce(u, axis=1); p = np.exp(u - lz[:, None]); i = np.arange(len(y))
        f += float((lz - u[i, y]).sum()); g += np.einsum("en,end->d", p @ Z - Z[y], X)
    return f / n + 0.5 * ridge * w @ w, g / n + ridge * w


@dataclass
class Entry:
    weights: np.ndarray                         # (len(NAMES),)
    constants: dict = field(default_factory=lambda: dict(CONSTANTS))     # the numbers of the walk the inputs were counted with (the chart's)
    dnp_reason_out: bool = True                 # who was available, as the chart's walk had it (``Chart.dnp_reason_out``)
    report: dict = field(default_factory=dict)

    def scores(self, c: Counted, out, stay, bench) -> np.ndarray:
        """(len(bench),) s_j of each bench player."""
        return inputs(c, out, stay, bench) @ self.weights

    def chances(self, c: Counted, out, stay, bench) -> np.ndarray:
        """(len(bench),) the chance each bench player is among the ``len(out)`` who come in; they add up to ``len(out)``."""
        Z = subsets(len(bench), len(out)); u = Z @ self.scores(c, out, stay, bench)
        return np.exp(u - np.logaddexp.reduce(u)) @ Z

    def save(self, path: Path) -> None:
        d = dict(weights=dict(zip(NAMES, self.weights.tolist())), constants={**self.constants, "dnp_reason_out": bool(self.dnp_reason_out)}, report=self.report)
        Path(path).write_text(json.dumps(d, indent=1))

    @staticmethod
    def load(path: Path) -> "Entry":
        """Refuses weights whose names are not this code's, and numbers this code cannot walk with (``chart.own_constants``)."""
        from nba_depth_chart.chart import own_constants
        d = json.loads(Path(path).read_text())
        if list(d["weights"]) != NAMES:
            raise ValueError(f"{path}: inputs {list(d['weights'])} are not this code's {NAMES}")
        constants, rule = own_constants(path, d.get("constants", {}))
        return Entry(np.array(list(d["weights"].values()), dtype=np.float64), constants, rule, d.get("report", {}))


def fit(events: list[Event], ridge: float = RIDGE, constants: dict | None = None, dnp_reason_out: bool = True) -> Entry:
    """Exact penalised maximum likelihood from zero. ``constants``, ``dnp_reason_out``: those of the walk the events come from."""
    from scipy.optimize import minimize
    res = minimize(_objective, np.zeros(len(NAMES)), args=(_groups(events), len(events), ridge), jac=True, method=SOLVER, options=SOLVER_OPTIONS)
    report = dict(n_events=len(events), mean_loss=float(res.fun), converged=bool(res.success), steps=int(res.nit), ridge=ridge)
    return Entry(res.x, dict(CONSTANTS if constants is None else constants), dnp_reason_out, report)


def score(entry: Entry, events: list[Event]) -> dict[str, np.ndarray]:
    """Per event: the log loss of the set that came in, and whether it was the most likely set."""
    loss, right = np.zeros(len(events)), np.zeros(len(events), bool)
    for q, e in enumerate(events):
        Z = subsets(len(e.came_in), int(e.came_in.sum())); u = Z @ (e.x @ entry.weights); y = int(np.flatnonzero((Z == e.came_in).all(1))[0])
        loss[q] = np.logaddexp.reduce(u) - u[y]; right[q] = int(np.argmax(u)) == y
    return dict(loss=loss, right=right)


def counted_law(constants: dict | None = None) -> Entry:
    """The counted graph alone: the fill rates, shared out over tonight's bench (weight one on ``fill``, zero on the rest)."""
    return Entry(np.eye(len(NAMES))[NAMES.index("fill")], dict(CONSTANTS if constants is None else constants))

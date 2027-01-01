"""The depth chart: a probability for every five of the available players to start.

    P(S | A) = exp u(S) / sum over fives B of A of exp u(B)
    u(S)     = sum over i in S of [priority_i + vacancy_i(A) + opponent_i]  +  sum over pairs in S of competition_ij  +  five(S)

    priority     what a player's own record says (``history.FEATURES``), the same whoever else is available: how often and how
                 long he has played and started, how well he has played of late, and how the team's last game went for him
    vacancy      who steps in: replacement history with the starters missing tonight, who stands behind them, what the team did
                 in earlier games like tonight's, and a starter's first game back (``replacement.py``)
    opponent     guard, big and height against the opponent's projected starters
    competition  two players of one position, two bigs, two guards; and from the two players' own history: how far one stands
                 behind the other on the depth chart, how alike and apart they are, how much they play together
    five         the five as a whole: how far its height is from that of the team's last five, how often it has started this
                 season, and how many guards and bigs it has (``five_inputs``)

Only available players can start, so the fit and tonight's forecast use the available set A; on the whole roster the same
law gives the five a team would start with everyone available. Fitted by exact maximum likelihood over all fives.

A chart fitted before an input existed has no weight for it: its lists of names are the leading part of this code's, and it
gives the law it gave then. Every priority input from the twelfth to the twentieth is made from one feature, added with it at the
end of ``FEATURES``: a chart with k of them uses the first k features. The eight after them (``SHAPES``) are made from the clock's
features, so a chart with them uses all twenty.

Who was available and the fixed numbers are a chart's own too (``Chart.dnp_reason_out``, ``Chart.constants``): a chart fitted
from 21 December 2026 counts out a player the box score marks DNP for a reason other than the coach's decision, and one fitted
from 22 December 2026 may walk the games with numbers of its own (``replacement.CONSTANTS``). A chart saved before then counts
every DNP as available and used the numbers of ``replacement.CONSTANTS``, and its tables are written as before.

A chart may also have a learned energy beside the linear one (``net.py``, ``Chart.net``): a player network added to each
player's score and a pair network to each five's energy. Only a chart saved with one has it. Its pair network may read each
player's window as well, his part in the team's last ten games (``history.window``, ``Chart.window``): such a chart needs the
players' windows wherever it needs the network's inputs.

An ensemble (``Chart.members``; ``docs/literature_ideas.md``, idea 10) is several charts with a network, fitted alike from networks
drawn with different seeds; its chance of a five is the mean of its members' chances,

    P(S | A) = (1 / K) sum over members k of P_k(S | A),

and a list longer than ``MAX_ROSTER`` is cut by the members' mean score. Its file holds the members' weights in ``members`` and
nothing at the top but what they share."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from functools import lru_cache
from itertools import combinations
from pathlib import Path

import numpy as np

from nba_depth_chart.history import FEATURES, MARGIN_CLIP
from nba_depth_chart.history import window as player_windows
from nba_depth_chart.net import Net
from nba_depth_chart.replacement import CONSTANTS, FIXED, PAIR_HISTORY, VACANCY, pair_inputs, vacancy_inputs

CLOCK = ["start_long_logit", "start_short", "minutes_long_48", "played_long", "returning", "new_team", "prev_started", "local_rate",
         "local_rate_x_games", "started_last2", "minutes_short_48"]          # the player's and the team's clocks: every chart has them
PLAY = ["game_score_short_10", "plus_minus_long_10", "plus_minus_short_10"]   # recent play, a tenth of the feature
LAST = ["promoted_half", "pulled_half", "minutes_starter_10", "minutes_reserve_10", "margin_starter_10", "start_run_log"]   # the team's last game
SHAPES = ["returning_x_start_long_logit", "returning_x_minutes_short_48", "new_team_x_minutes_long_48", "start_long_logit_above_-2",
          "start_long_logit_above_0", "start_long_logit_above_2", "minutes_long_48_above_0.25", "minutes_long_48_above_0.5"]   # of the clock's inputs
PRIORITY = CLOCK + PLAY + LAST + SHAPES
PAIR_ROLES = ["same_position", "two_bigs", "two_guards"]                     # counted from the listed positions
PAIR = PAIR_ROLES + PAIR_HISTORY                                             # then the pair's own history
OPPONENT = ["guard_x_guards", "big_x_bigs", "height_x_height"]
MAKEUP = [(3, 1), (2, 2), (3, 2), (4, 1), (2, 0), (3, 0), (1, 1), (1, 2), (4, 0), (2, 3)]   # (guards, bigs) of a five, against two guards and a big
FIVE = ["height_change", "times_started", *(f"makeup_g{g}_b{b}" for g, b in MAKEUP), "makeup_other"]
RIDGE = 1e-2
SOLVER, SOLVER_OPTIONS = "L-BFGS-B", dict(maxiter=500, ftol=1e-13, gtol=1e-8)     # scipy.optimize.minimize, from zero, with the exact gradient
MAX_ROSTER = 22                                 # a longer list is cut to the best 22 before every five is enumerated
_F = {f: k for k, f in enumerate(FEATURES)}


def priority_inputs(feats: np.ndarray) -> np.ndarray:
    """(m, len(PRIORITY)) from the raw features."""
    f = np.asarray(feats, dtype=np.float64); p = np.clip(f[:, _F["start_long"]], 0.01, 0.99); logit = np.log(p / (1 - p))
    ml, ms, ret, new = f[:, _F["minutes_long"]] / 48.0, f[:, _F["minutes_short"]] / 48.0, f[:, _F["returning"]], f[:, _F["new_team"]]
    return np.stack([logit, f[:, _F["start_short"]], ml, f[:, _F["played_long"]], ret, new, f[:, _F["prev_started"]], f[:, _F["local_rate"]],
                     f[:, _F["local_rate"]] * np.minimum(f[:, _F["local_games"]], 10.0) / 10.0, f[:, _F["started_last2"]], ms,
                     f[:, _F["game_score_short"]] / 10, f[:, _F["plus_minus_long"]] / 10, f[:, _F["plus_minus_short"]] / 10,
                     f[:, _F["promoted_half"]], f[:, _F["pulled_half"]], f[:, _F["minutes_starter"]] / 10, f[:, _F["minutes_reserve"]] / 10,
                     np.clip(f[:, _F["margin_starter"]], -MARGIN_CLIP, MARGIN_CLIP) / 10, np.log1p(f[:, _F["start_run"]]),
                     ret * logit, ret * ms, new * ml, *(np.maximum(logit - k, 0.0) for k in (-2.0, 0.0, 2.0)),
                     *(np.maximum(ml - k, 0.0) for k in (0.25, 0.5))], axis=1)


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


@lru_cache(maxsize=32)
def _five_rows(n: int) -> dict:
    """The row of each five (its players, ascending) in ``fives(n)``."""
    return {c: q for q, c in enumerate(combinations(range(n), 5))}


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
class FiveContext:
    """What the terms of the whole five need beyond the players' roles (``five_context``)."""
    last_height: float                          # the scaled heights of the team's last five, summed; nan unless all five are listed
    starts: dict = field(default_factory=dict)  # (a five's players, ascending) -> how many of this season's earlier complete games it started

    def within(self, ix) -> "FiveContext":
        """The same over the players ``ix`` (ascending): a five with a player outside them is left out."""
        at = {int(j): q for q, j in enumerate(ix)}
        return FiveContext(self.last_height, {tuple(at[j] for j in s): n for s, n in self.starts.items() if all(j in at for j in s)})


def five_context(feats: np.ndarray, roles: np.ndarray, past: np.ndarray | None) -> FiveContext:
    """For a row's players: the summed height of the five that started the team's last complete game (``prev_started``), when all
    five are on the list; and the fives that started this season's earlier complete games (``Row.past``), when all five are."""
    prev = np.asarray(feats)[:, _F["prev_started"]] > 0; starts: dict = {}
    for g in (np.flatnonzero(past[..., 1].sum(1) == 5) if past is not None and len(past) else []):
        s = tuple(np.flatnonzero(past[g, :, 1]).tolist()); starts[s] = starts.get(s, 0) + 1
    return FiveContext(float(roles[prev, 5].sum()) if prev.sum() == 5 else math.nan, starts)


def five_inputs(Z: np.ndarray, roles: np.ndarray, context: FiveContext | None) -> np.ndarray:
    """(C, len(FIVE)) for the fives Z (C, n) of players with ``roles`` (n, 6) and their ``context``:

    height_change   -(the five's summed scaled height less that of the team's last five) squared; zero unless all of the last five
                    are listed
    times_started   log(1 + the times the five started this season's earlier complete games)
    makeup_gG_bB    1 for a five of G guards and B bigs (either guard step, either big step); two guards and a big is the base
    makeup_other    1 for any other make-up

    Without ``context`` every term is zero."""
    out = np.zeros((len(Z), len(FIVE)))
    if context is None:
        return out
    if math.isfinite(context.last_height):
        out[:, 0] = -(Z @ roles[:, 5] - context.last_height) ** 2
    rows = _five_rows(Z.shape[1])
    for s, n in context.starts.items():
        out[rows[s], 1] = np.log1p(n)
    guards, bigs = (np.rint(x).astype(int) for x in build_counts(Z @ roles[:, :5]))
    code = 10 * guards + bigs; named = np.array([10 * g + b for g, b in MAKEUP])
    out[:, 2:-1] = code[:, None] == named[None, :]
    out[:, -1] = ~np.isin(code, [21, *named.tolist()])
    return out


def own_constants(where, saved: dict) -> tuple[dict, bool]:
    """(the numbers a chart was fitted with, its dnp_reason_out) from the constants it was saved with (``Chart.load``)."""
    saved = dict(saved); rule = saved.pop("dnp_reason_out", False)
    if not isinstance(rule, bool):
        raise ValueError(f"{where}: dnp_reason_out is {rule!r}, not true or false")
    unknown = [k for k in saved if k not in CONSTANTS]
    if unknown:
        raise ValueError(f"{where}: fitted with the constants {unknown}, which this code does not know")
    other = {k: v for k, v in saved.items() if k in FIXED and v != CONSTANTS[k]}
    if other:
        raise ValueError(f"{where}: fitted with the constants {other}, this code has {({k: CONSTANTS[k] for k in other})}")
    bad = [k for k, v in saved.items() if k not in FIXED and not _like(v, CONSTANTS[k])]
    if bad:
        raise ValueError(f"{where}: the constants {bad} are not numbers of the code's form")
    return {**CONSTANTS, **saved}, rule


def _like(value, default) -> bool:
    """A finite number where the code has a number; as many finite numbers where it has a list."""
    number = lambda x: isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)                          # noqa: E731
    return isinstance(value, list) and len(value) == len(default) and all(map(number, value)) if isinstance(default, list) else number(value)


@dataclass
class Chart:
    priority: np.ndarray
    vacancy: np.ndarray
    opponent: np.ndarray
    pair: np.ndarray
    opponent_mean: np.ndarray
    report: dict = field(default_factory=dict)
    dnp_reason_out: bool = False                # whether a DNP for a reason other than the coach's decision was out (``games.rosters``)
    five: np.ndarray = field(default_factory=lambda: np.zeros(0))       # the terms of the whole five (``FIVE``); none before 22 December 2026
    constants: dict = field(default_factory=lambda: dict(CONSTANTS))     # the fixed numbers it was fitted with (``replacement.CONSTANTS``)
    net: Net | None = None                      # the learned energy beside the linear one (``net.py``); none before 28 December 2026
    members: list = field(default_factory=list)  # an ensemble's charts, whose chances it averages; its own weights are then its first member's

    @property
    def pair_history(self) -> bool:
        """Whether the chart has weights for the pair's own history; one fitted before those inputs has not."""
        return len(self.pair) > len(PAIR_ROLES)

    @property
    def window(self) -> bool:
        """Whether its network reads each player's window (``history.window``); an ensemble's members all do or none does."""
        return self.net is not None and self.net.window

    @property
    def features(self) -> list[str]:
        """The features its priority inputs are made from."""
        return FEATURES[:min(len(self.priority), len(FEATURES))]

    def scores(self, feats, roles, pairs, available, opponent_build=None, members=None, past=None, vacancy=None) -> np.ndarray:
        """(m,) a player's part of u for tonight's available set. ``members``, ``past``: the row's, for the earlier games like tonight's
        and a starter's first game back. ``vacancy``: the row's ``vacancy_inputs`` with ``available``, when the caller has them. An
        ensemble's: (m, members), each member's."""
        v = vacancy_inputs(feats, roles, pairs, available, members, past, self.constants) if vacancy is None else vacancy; f = priority_inputs(feats)
        if self.members:
            return np.stack([c.scores(feats, roles, pairs, available, opponent_build, members, past, v) for c in self.members], 1)
        s = f[:, :len(self.priority)] @ self.priority + v[:, :len(self.vacancy)] @ self.vacancy
        if opponent_build is not None:
            s = s + build(roles) @ (self.opponent * (np.asarray(opponent_build) - self.opponent_mean))
        if self.net is not None:
            s = s + self.net.player(np.concatenate([f, v, roles], 1))
        return s

    def net_inputs(self, feats, roles, vacancy) -> np.ndarray | None:
        """(m, len(net.names())) the network's inputs of a row's players, with the row's ``vacancy_inputs``; None without a network."""
        return None if self.net is None else np.concatenate([priority_inputs(feats), vacancy, roles], 1)

    def log_probs(self, scores, roles, among=None, pair=None, five=None, net=None, window=None) -> tuple[np.ndarray, np.ndarray]:
        """(log P of every five, (C, m) the fives) among the players ``among`` (bool; default everyone). ``pair``: (m, m,
        len(PAIR_HISTORY)) from ``replacement.pair_inputs``; without it the pair's own history counts for nothing. ``five``: the row's
        ``five_context``; without it the terms of the whole five count for nothing. ``net``: the players' ``net_inputs``, which a
        chart with a network needs, with ``pair``; ``window``: the players' windows (``history.window``), which one whose network reads
        them needs too. An ensemble's ``scores`` are its members' (``scores``) and its chances their mean."""
        scores = np.asarray(scores)
        if self.members and (scores.ndim != 2 or scores.shape[1] != len(self.members)):
            raise ValueError("an ensemble needs each member's scores (Chart.scores)")
        mean = scores.mean(1) if self.members else scores
        ix = np.flatnonzero(np.ones(len(mean), bool) if among is None else among)
        if len(ix) > MAX_ROSTER:
            ix = np.sort(ix[np.argsort(-mean[ix])[:MAX_ROSTER]])
        Z = fives(len(ix))
        if self.members:
            lp = np.stack([c._log_probs(Z, ix, scores[:, k], roles, pair, five, net, window) for k, c in enumerate(self.members)])
            lp = np.logaddexp.reduce(lp, 0) - math.log(len(self.members))
        else:
            lp = self._log_probs(Z, ix, scores, roles, pair, five, net, window)
        full = np.zeros((len(Z), len(scores))); full[:, ix] = Z
        return lp, full

    def _log_probs(self, Z, ix, scores, roles, pair, five, net, window=None) -> np.ndarray:
        """(C,) log P of the fives Z of the players ix, from this chart's energy alone."""
        k = len(PAIR_ROLES); u = Z @ scores[ix] + competition(Z, roles[ix]) @ self.pair[:k]
        if pair is not None and self.pair_history:
            u = u + pair_sums(np.asarray(pair)[np.ix_(ix, ix)])[:, :len(self.pair) - k] @ self.pair[k:]
        if five is not None and len(self.five):
            u = u + five_inputs(Z, roles[ix], five.within(ix))[:, :len(self.five)] @ self.five
        if self.net is not None:
            if net is None or pair is None:
                raise ValueError("a chart with a network needs the players' net_inputs and the pair inputs")
            if self.net.window and window is None:
                raise ValueError("a chart whose network reads the window needs the players' windows (history.window)")
            u = u + pair_sums(self.net.pair(np.asarray(net)[ix], np.asarray(pair)[np.ix_(ix, ix)], np.asarray(window)[ix] if self.net.window else None)[..., None])[:, 0]
        return u - np.logaddexp.reduce(u)

    def priority_scores(self, feats) -> np.ndarray:
        """(m,) the priority part of each player's score; an ensemble's, the mean of its members'."""
        f = priority_inputs(feats)
        return np.mean([f[:, :len(c.priority)] @ c.priority for c in self.members], 0) if self.members else f[:, :len(self.priority)] @ self.priority

    def _weights(self) -> dict:
        d = dict(priority=dict(zip(PRIORITY, self.priority.tolist())), vacancy=dict(zip(VACANCY, self.vacancy.tolist())),
                 opponent=dict(zip(OPPONENT, self.opponent.tolist())), pair=dict(zip(PAIR, self.pair.tolist())))
        if len(self.five):
            d["five"] = dict(zip(FIVE, self.five.tolist()))
        return d

    def save(self, path: Path) -> None:
        """The weights, the chart's own numbers and its availability rule (``dnp_reason_out`` among the constants); the terms of the
        whole five only when it has them. An ensemble's: ``average`` ("chances") and its members' weights, networks and reports in
        ``members``; the numbers, the availability rule and ``opponent_mean`` are theirs, at the top."""
        if self.members:
            d = dict(average="chances", members=[{**c._weights(), "net": c.net.to_dict(), "report": c.report} for c in self.members])
        else:
            d = self._weights()
        d.update(opponent_mean=self.opponent_mean.tolist(), constants={**self.constants, "dnp_reason_out": bool(self.dnp_reason_out)}, report=self.report)
        if self.net is not None and not self.members:
            d["net"] = self.net.to_dict()
        Path(path).write_text(json.dumps(d, indent=1))

    @staticmethod
    def load(path: Path) -> "Chart":
        """Refuses weights this code cannot score with: names that differ from its own, a constant it does not know, or one of
        ``replacement.FIXED`` with another value than its own. The priority, vacancy, pair and five inputs of an earlier chart may
        stop short of this code's (a leading part of them, in order): the inputs added since are then left out. The other constants
        are the chart's own; one it was saved without has the value of ``replacement.CONSTANTS``, which every chart had before it
        could have its own. ``dnp_reason_out`` may be either; a chart saved before it existed counted every DNP as available. A network
(``net``) must have this code's inputs, and the chart beside it every input. An ensemble (``members``) must average chances, and
each member have a network and every input."""
        d = json.loads(Path(path).read_text()); constants, rule = own_constants(path, d.get("constants", {}))

        def one(w: dict, report: dict) -> Chart:
            for part, names, least in (("priority", PRIORITY, len(CLOCK)), ("vacancy", VACANCY, 0), ("opponent", OPPONENT, len(OPPONENT)), ("pair", PAIR, len(PAIR_ROLES)),
                                       ("five", FIVE, 0)):
                have = list(w.get(part, {})) if part == "five" else list(w[part])
                if have != names[:len(have)] or len(have) < least:
                    raise ValueError(f"{path}: {part} inputs {have} are not this code's {names}")
            net = None
            if "net" in w:
                net = Net.from_dict(w["net"], path)
                if [len(w[k]) for k in ("priority", "vacancy", "pair")] + [len(w.get("five", {}))] != [len(PRIORITY), len(VACANCY), len(PAIR), len(FIVE)]:
                    raise ValueError(f"{path}: a network beside a chart without every input")
            return Chart(*(np.array(list(w[k].values())) for k in ("priority", "vacancy", "opponent", "pair")), np.array(d["opponent_mean"]), report, rule,
                         np.array(list(w.get("five", {}).values()), dtype=np.float64), constants, net)

        if "members" not in d:
            return one(d, d.get("report", {}))
        if d.get("average") != "chances" or not d["members"] or any(k in d for k in ("priority", "net")):
            raise ValueError(f"{path}: an ensemble averages the chances of its members, and has no weights of its own")
        members = [one(w, w.get("report", {})) for w in d["members"]]
        if any(c.net is None for c in members):
            raise ValueError(f"{path}: every member of an ensemble has a network")
        if len({c.net.window for c in members}) > 1:
            raise ValueError(f"{path}: some members of the ensemble read the window and some do not")
        first = members[0]
        return Chart(first.priority, first.vacancy, first.opponent, first.pair, first.opponent_mean, d.get("report", {}), rule, first.five, constants, first.net, members)


@dataclass
class Opening:
    """One observed opening: everything the likelihood needs, over the available players."""
    key: tuple; season: int; date: object
    prior: np.ndarray; vacancy: np.ndarray; roles: np.ndarray; feats: np.ndarray
    started: np.ndarray                         # (n,) bool
    own_build: np.ndarray; opponent: int
    opponent_build: np.ndarray | None = None
    pair: np.ndarray | None = None              # (n, n, len(PAIR_HISTORY))
    five: FiveContext | None = None             # over the available players
    window: np.ndarray | None = None            # (n, history.WINDOW, len(history.WINDOW_ENTRIES)) each available player's window


def openings(rows, const: dict = CONSTANTS) -> list[Opening]:
    """The fitted openings of a walk: complete games with five starters, each with its opponent's projected build. ``const``: the
    numbers the rows were walked with (``Chart.constants``)."""
    out, builds = [], {}
    for r in rows:
        a = r.available; b = projected_build(r.feats, r.roles, a); builds[(r.game_id, r.team_id)] = b
        if r.started is None or int(r.started.sum()) != 5:
            continue
        v = vacancy_inputs(r.feats, r.roles, r.pairs, a, r.members, r.past, const)
        out.append(Opening((r.game_id, r.team_id), r.season, r.date, priority_inputs(r.feats)[a], v[a], r.roles[a], r.feats[a], r.started[a], b, r.opponent,
                           pair=pair_inputs(r.feats, r.roles, r.pairs, const)[np.ix_(a, a)], five=five_context(r.feats, r.roles, r.past).within(np.flatnonzero(a)),
                           window=player_windows(r)[a]))
    for o in out:
        o.opponent_build = builds.get((o.key[0], o.opponent))
    return out


def fit(ops: list[Opening], vacancy: list[str] | None = None, ridge: float = RIDGE, priority: list[str] | None = None, pair: list[str] | None = None,
        five: list[str] | None = None, constants: dict | None = None, maxiter: int | None = None) -> Chart:
    """Exact penalised maximum likelihood. ``vacancy``, ``priority``, ``pair``, ``five``: the inputs to use (default all); the others
    stay at zero. The three pair inputs counted from positions are always used. ``constants``: the numbers the openings were made
    with (``openings``), kept with the chart (default ``replacement.CONSTANTS``). ``maxiter``: the solver's most steps, if not those
    of ``SOLVER_OPTIONS``."""
    from scipy.optimize import minimize
    use = [k for k, v in enumerate(VACANCY) if vacancy is None or v in vacancy]; own = [k for k, v in enumerate(PRIORITY) if priority is None or v in priority]
    two = [k for k, v in enumerate(PAIR_HISTORY) if pair is None or v in pair]; fv = [k for k, v in enumerate(FIVE) if five is None or v in five]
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
        if fv:
            C = np.concatenate([C, np.stack([five_inputs(Z, o.roles, o.five)[:, fv].astype(np.float32) for o in os])], axis=-1)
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
    options = dict(SOLVER_OPTIONS, **({} if maxiter is None else dict(maxiter=int(maxiter))))
    res = minimize(objective, np.zeros(d + nr + len(two) + len(fv)), jac=True, method=SOLVER, options=options)
    w = res.x; np_, nv, nt = len(own), len(use), len(two); pri, vac, par, fiv = np.zeros(len(PRIORITY)), np.zeros(len(VACANCY)), np.zeros(len(PAIR)), np.zeros(len(FIVE))
    pri[own] = w[:np_]; vac[use] = w[np_:np_ + nv]; par[:nr] = w[d:d + nr]; par[[nr + k for k in two]] = w[d + nr:d + nr + nt]; fiv[fv] = w[d + nr + nt:]
    report = dict(n_openings=N, mean_loss=float(res.fun), converged=bool(res.success), steps=int(res.nit), maxiter=options["maxiter"])
    return Chart(pri, vac, w[np_ + nv:d], par, mean, report, five=fiv, constants=dict(CONSTANTS if constants is None else constants))


def score(chart: Chart, ops: list[Opening]) -> dict[str, np.ndarray]:
    """Per opening: log loss, whether the most likely five is right, and starters of it that are right."""
    loss, exact, hit = [], [], []

    def player_scores(c: Chart, o: Opening, x) -> np.ndarray:
        if c.members:
            return np.stack([player_scores(m, o, x) for m in c.members], 1)
        s = o.prior[:, :len(c.priority)] @ c.priority + o.vacancy[:, :len(c.vacancy)] @ c.vacancy
        if o.opponent_build is not None:
            s = s + build(o.roles) @ (c.opponent * (o.opponent_build - c.opponent_mean))
        return s if x is None else s + c.net.player(x)

    for o in ops:
        x = None if chart.net is None else np.concatenate([o.prior, o.vacancy, o.roles], 1); s = player_scores(chart, o, x)
        lp, Z = chart.log_probs(s, o.roles, pair=o.pair, five=o.five, net=x, window=o.window); y = int(np.flatnonzero((Z == o.started).all(1))[0]); k = int(np.argmax(lp))
        loss.append(-lp[y]); exact.append(k == y); hit.append(Z[k] @ o.started)
    return dict(loss=np.array(loss), exact=np.array(exact, float), hit=np.array(hit))

"""Who comes in at any change: the every-change law.

At every regulation change with five on court before and after and as many coming in as going out, the set Out leaves the five on
court C and a set In of |Out| players comes in from the bench B: every available player off the court, starters who have left
included, less those disqualified (six personal fouls, or ejected, before the change). Over every set I of |Out| players of B,

    P(In = I | Out, C, B, the game so far) = exp(S(I)) / sum over sets I' of |Out| players of B of exp(S(I'))
    S(I) = sum_{j in I} s_j  +  sum_{j < j' in I} q_{jj'} . (v + sum_{r : the change is of regime r} v_r)
    s_j = x_j . (w + sum_{r : the change is of regime r} w_r  +  started_j u)

x_j is player j's 28 inputs (``BASE``): the entry law's 13 counted before the game (``entry.inputs``), 8 of the game so far (``GAME``),
3 of fouls (``FOUL``) and 4 of the score (``MARGIN``). w are the shared weights; each regime r of ``REGIMES`` has a copy w_r, added when the change is of it, and
read from what is known at the change, never from who came in:

    first   a starter leaves the court for the first time in the game, and it is not the start of a period
    ps      the start of a period
    bench   only players who did not start leave, and it is not the start of a period
    both    starters and players who did not start leave together, and it is not the start of a period

(first and both can hold together.) The game inputs of bench player j at the change at second t (seconds of regulation, 0 .. 2879,
the change between seconds t - 1 and t):

    started       1 if j started the game
    played        1 if j has played before second t
    log_rest      log(1 + seconds since j last left the court) / log(1 + 2880), if j has played; 0 if not
    budget_left   (60 * j's recent minutes a game, the chart's minutes_short - seconds j has played before t) / 2880
    swap_back     the number of leavers who came on at the second j last went off (j comes back for the player who replaced j)
    late_starter  started * t / 2880
    ps_started    started, at the start of a period;  ps_played: played, at the start of a period (0 at any other change)

and of fouls, counting j's personal fouls at seconds before t (``fouls``):

    fouls6        fouls / 6
    foul_trouble  max(0, fouls - the period's number), the period being 1 + t // 720 (at most 4)
    five_fouls    1 if fouls >= 5

and of the score: with m the team's score less the other's after the last scoring action at a second before t (``margins``; a score
at the change's own second may follow it), g = min(|m|, 30) / 10 and late = t / 2880,

    gap_started       started * g                       a starter comes back less in a lopsided game
    gap_late_started  started * g * late                the same, growing through the game
    gap_late_minutes  minutes_long_48 * g * late        late in a lopsided game, who usually plays little comes in
    close_q4_started  started * [t >= 2160] * [|m| <= 6]    starters close a close fourth quarter

Which team leads was tried and added nothing (docs/single_entry_law_plan.md).

q_{jj'} are the inputs of a pair of bench players who come in together (``TOGETHER``): the entry law's stay inputs between them, counted
before the game (``entry.counted(...).stay``, the same both ways),

    lift      j and j' on court together more than their minutes alone would give
    conflict  together less than that
    bigs      both are bigs;  guards: both are guards

with shared weights v and a copy v_r for each regime, as for s_j. With one coming in there is no pair and the law is as before. Whether
two left the court at the same second was tried as a fifth pair input and added little (docs/single_entry_law_plan.md).

u is a copy of the 28 weights for a bench player who started the game (``STARTER``, started_j his ``started`` input), the same at
every change: a starter comes back on his own clock (his rest counts far more than a bench player's) and the bench by role. It was
chosen on 2023-24 against a copy only at changes where bench players alone left, and both (docs/literature_ideas.md, 1b).

Fitted by exact penalised maximum likelihood over every set that could have come in, from zero, with a ridge of ``RIDGE[0]`` on the
shared weights (of players and of pairs) and ``RIDGE[1]`` on the copies (the regimes' and the starters'). The bench (disqualified players counted) is at most ``entry.MAX_BENCH``; a change in
which a disqualified player came in is left out. New inputs go at the end of ``BASE``; ``Change.load`` gives a version fitted before
some of them (its names a leading part of ``BASE``, each with its copies) zero weight on those it lacks, and a version fitted before the
pair inputs or before the starter copy zero weight on them, which changes none of its chances; it refuses any other names.

A law may carry networks beside this linear score (``change_net``, saved under ``net`` in change.json): they add to s_j a player network
of his inputs, the regimes and his inputs of the chart's network, and a network of him with each player who left. Its events and
``scores`` then need the chart inputs (``game_events(..., net=True)``, ``Event.net_inputs``)."""
from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path

import numpy as np

from nba_depth_chart import entry as E
from nba_depth_chart.games import PERIOD_S, PERIODS, T_REG
from nba_depth_chart.history import FEATURES
from nba_depth_chart.replacement import CONSTANTS

GAME = ["started", "played", "log_rest", "budget_left", "swap_back", "late_starter", "ps_started", "ps_played"]
FOUL = ["fouls6", "foul_trouble", "five_fouls"]
MARGIN = ["gap_started", "gap_late_started", "gap_late_minutes", "close_q4_started"]
BASE = E.NAMES + GAME + FOUL + MARGIN
REGIMES = ["first", "ps", "bench", "both"]
TOGETHER = ["together:lift", "together:conflict", "together:bigs", "together:guards"]     # of a pair coming in: entry.counted(...).stay
STARTER = [f"starter:{n}" for n in BASE]       # the copy for a bench player who started the game
NAMES = BASE + [f"{r}:{n}" for r in REGIMES for n in BASE] + TOGETHER + [f"{r}:{n}" for r in REGIMES for n in TOGETHER] + STARTER
_NP = len(BASE) * (1 + len(REGIMES))           # where the pairs' weights begin
_NQ = _NP + len(TOGETHER) * (1 + len(REGIMES))  # where the starter copy begins
BLOCKS = ["shared", *REGIMES, "starter"]        # the blocks of weights a build's tables score with, one column each (``Change.blocks``)
PAIR_BLOCKS = ["shared", *REGIMES]              # those of the pairs' weights
_ST = BASE.index("started")
RIDGE = (1e-3, 1e-5)                            # on the shared weights, on the copies (the regimes' and the starters')
SOLVER_OPTIONS = dict(maxiter=2000)            # the starter copy took 973 steps on 2018-19 .. 2022-23
DISQUALIFIED = 6                                # personal fouls
_MS = FEATURES.index("minutes_short")
_ML = E.NAMES.index("minutes_long_48")
CLOSE, CLOSE_FROM = 6, 3 * PERIOD_S             # points, and the second the fourth quarter begins
_LOG_T = np.log1p(T_REG)

# Fouls that count towards disqualification: every PlayByPlayV3 Foul action but these. A double personal gives both players a foul.
_NON_PERSONAL = re.compile(r"Technical|Tech Foul|\bT\.Foul|Delay|Defensive 3|Excess Timeout|Hanging|Flopping", re.IGNORECASE)
_DOUBLE = re.compile(r"Double Personal - (.+?) \(\d+ PF\)\s*,\s*(.+?) \(\d+ PF\)", re.IGNORECASE)
_ISO = re.compile(r"PT(\d+)M([\d.]+)S")


def second(period: int, clock: str) -> int:
    """The regulation second (0 .. 2879) of a clock reading such as PT10M43.00S in a period: whole seconds elapsed in the game."""
    m = _ISO.match(str(clock)); remaining = int(m.group(1)) * 60 + float(m.group(2))
    return min((period - 1) * PERIOD_S + int((PERIOD_S - remaining) // 1), T_REG - 1)


def _plain(name) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", str(name or "")) if not unicodedata.combining(c)).strip()


def fouls(actions) -> tuple[dict, dict]:
    """From PlayByPlayV3 actions (``hub.actions``): ({(game_id, team_id, player_id): sorted seconds of personal fouls},
    {(game_id, team_id, player_id): second of ejection})."""
    out, ejected = {}, {}
    for gid, g in actions.groupby("GAME_ID", sort=False):
        acts = g.to_dict(orient="records")
        named = {(int(a["teamId"]), int(a["personId"])): _plain(a["playerName"]) for a in acts if a["personId"] and a["teamId"]}
        for a in acts:
            if not a["personId"] or not a["teamId"]:
                continue
            key = (gid, int(a["teamId"]), int(a["personId"])); t = second(int(a["period"]), a["clock"])
            if a["actionType"] == "Ejection":
                ejected[key] = min(t, ejected.get(key, T_REG)); continue
            desc = a["description"] or ""
            if _NON_PERSONAL.search(a["subType"] or "") or _NON_PERSONAL.search(desc):
                continue
            out.setdefault(key, []).append(t)
            dbl = _DOUBLE.search(desc)
            if dbl:
                names = {_plain(x) for x in dbl.groups()}; other = [k for k, n in named.items() if n in names and k[0] != int(a["teamId"])]
                if len(other) == 1:
                    out.setdefault((gid, *other[0]), []).append(t)
    return {k: np.sort(np.array(v)) for k, v in out.items()}, ejected


def margins(actions) -> dict:
    """From PlayByPlayV3 actions (``hub.scores``): {game_id: (home team id, seconds of the scoring actions in order, the home team's
    score less the visitors' after each)}. The home team is the team of the actions marked "h"."""
    home = actions[(actions.location == "h") & (actions.teamId > 0)].groupby("GAME_ID").teamId.agg(lambda x: int(x.mode().iloc[0]))
    sc = actions[actions.scoreHome.notna()].copy(); sc["sec"] = [second(int(p), c) for p, c in zip(sc.period, sc.clock)]
    sc = sc.sort_values(["GAME_ID", "period", "sec", "actionNumber"]); out = {}
    for gid, g in sc.groupby("GAME_ID", sort=False):
        if gid in home.index:
            out[gid] = (int(home[gid]), g.sec.to_numpy(np.int64), (g.scoreHome.astype(int) - g.scoreAway.astype(int)).to_numpy(np.int64))
    return out


def margin(table: dict, game_id: str, team_id: int, t: int) -> int:
    """The team's score less the other's after the last scoring action at a second before t (``margins``' table)."""
    if game_id not in table:
        raise KeyError(f"no score for game {game_id}: the margin inputs need its play-by-play")
    home, sec, m = table[game_id]; i = int(np.searchsorted(sec, t, side="left")) - 1; v = int(m[i]) if i >= 0 else 0
    return v if int(team_id) == home else -v


def margin_inputs(started: np.ndarray, minutes_long_48: np.ndarray, m: int, t: int) -> np.ndarray:
    """(n, len(MARGIN)) the score inputs of bench players who started (``started``, 0/1) and play ``minutes_long_48``, at margin m."""
    g = min(abs(m), 30) / 10; late = t / T_REG; st = np.asarray(started, float)
    return np.stack([st * g, st * g * late, np.asarray(minutes_long_48, float) * g * late, st * float(t >= CLOSE_FROM and abs(m) <= CLOSE)], axis=1)


@dataclass
class Event:
    """A change: the bench's inputs, who of the bench came in, and what is known of the change."""
    game_id: str; team_id: int; season: int
    t: int                                      # the second the new five is first on court
    bench: np.ndarray                           # (n,) player ids, disqualified players left out
    base: np.ndarray                            # (n, len(BASE)) float32
    came_in: np.ndarray                         # (n,) bool
    regimes: np.ndarray                         # (len(REGIMES),) bool
    starters_left: int; starters_in: int; k: int
    margin: int = 0                             # the team's score less the other's (``margin``)
    pairs: np.ndarray | None = None             # (n, n, len(TOGETHER)) float32: the pair inputs among the bench, zero on the diagonal
    r: np.ndarray | None = None                 # with net=True (``change_net``): (n, len(net.names())) the bench's chart inputs (``Chart.net_inputs``)
    r_out: np.ndarray | None = None             # (k, ...) those of who left
    history_out: np.ndarray | None = None       # (n, k, len(PAIR_HISTORY)) the chart's pair history of each bench player with each who left
    left: np.ndarray | None = None              # (k,) player ids of who left, in the order of r_out

    def net_inputs(self):
        """(r, r_out, history_out), for ``Change.scores``; None without them."""
        return None if self.r is None else (self.r, self.r_out, self.history_out)

    def x(self) -> np.ndarray:
        """(n, len(BASE) * (2 + len(REGIMES))): the inputs, a copy for each regime, zero where the change is not of it, then a copy
        for the players who started the game, zero for the others."""
        return np.concatenate([self.base] + [self.base * np.float32(r) for r in self.regimes] + [self.base * self.base[:, [_ST]]], axis=1)

    @property
    def who_left(self) -> str:
        if self.regimes[1]:
            return "period start"
        return ("bench only" if self.starters_left == 0 else "both" if self.starters_left < self.k else
                "starters, a first exit" if self.regimes[0] else "starters, later")


def game_events(row, game, const: dict, fouls_: dict, ejected: dict, scores: dict, left_out: Counter | None = None, net: bool = False) -> list[Event]:
    """The changes of a played game: ``row`` is what was known before it (``history.Row``), ``game`` its rotation (``history.Game``),
    ``fouls_``, ``ejected`` as ``fouls`` gives them, ``scores`` as ``margins`` does. ``left_out``: counts the changes not made events,
    by reason. ``net``: also the chart inputs the networks of ``change_net`` read (with the game's available players)."""
    if not game.complete or game.packed is None or int(game.started.sum()) != 5:
        return []
    left_out = Counter() if left_out is None else left_out
    X = game.matrix(); started = game.started.astype(bool); avail = game.available.astype(bool); m = len(started); ids = [int(p) for p in game.members]
    cs = np.vstack([np.zeros((1, m), np.int64), X.cumsum(0)])                 # cs[t]: seconds played before second t
    last_out = np.full(m, -1); last_in = np.where(X[0], 0, -1); gone = np.zeros(m, bool); budget = row.feats[:, _MS] * 60.0
    F = [fouls_.get((row.game_id, row.team_id, p), np.zeros(0, int)) for p in ids]
    ej = np.array([ejected.get((row.game_id, row.team_id, p), T_REG + 1) for p in ids])
    c, out, rn = None, [], None
    for t in np.flatnonzero((X[1:] != X[:-1]).any(1)) + 1:
        before, after = X[t - 1], X[t]; left = before & ~after; came = ~before & after; ps = t % PERIOD_S == 0
        first = left & started & ~gone; bench = avail & ~before
        why = ("not five on court" if before.sum() != 5 or after.sum() != 5 else
               "an unavailable player came in" if (came & ~bench).any() else "not as many in as out" if came.sum() != left.sum() else
               "nobody left" if not left.any() else "a bench too long" if bench.sum() > E.MAX_BENCH else None)
        b = np.flatnonzero(bench)
        nf = np.array([int((F[j] < t).sum()) for j in b], float); disq = (nf >= DISQUALIFIED) | (ej[b] < t)
        if why is None and (disq & came[b]).any():
            why = "a disqualified player came in"
        if why:
            left_out[why] += 1
        else:
            c = c or E.counted(row.feats, row.roles, row.pairs, const); o = np.flatnonzero(left)
            played = cs[t, b] > 0; st = started[b].astype(float)
            rest = np.where(played & (last_out[b] >= 0), np.log1p(t - np.maximum(last_out[b], 0)) / _LOG_T, 0.0)
            swap = np.array([sum(last_out[j] >= 0 and last_out[j] == last_in[i] for i in o) for j in b], float)
            g = np.stack([st, played.astype(float), rest, (budget[b] - cs[t, b]) / T_REG, swap, st * t / T_REG, st * ps, played * float(ps)], axis=1)
            period = min(t // PERIOD_S, PERIODS - 1) + 1
            f = np.stack([nf / DISQUALIFIED, np.maximum(0, nf - period), (nf >= 5).astype(float)], axis=1)
            x = E.inputs(c, o, np.flatnonzero(before & after), b); mg = margin(scores, row.game_id, row.team_id, int(t))
            x = np.concatenate([x, g, f, margin_inputs(st, x[:, _ML], mg, int(t))], axis=1).astype(np.float32)
            sl, k = int((left & started).sum()), int(left.sum())
            regimes = np.array([bool(first.any()) and not ps, ps, not ps and sl == 0, not ps and 0 < sl < k])
            keep = b[~disq]; P = c.stay[np.ix_(keep, keep)].astype(np.float32); P[np.arange(len(keep)), np.arange(len(keep))] = 0.0
            ev = Event(row.game_id, row.team_id, row.season, int(t), game.members[keep].astype(np.int64), x[~disq], came[keep], regimes,
                       sl, int((came & started).sum()), k, mg, P)
            if net:
                if rn is None:
                    rn, qh = _chart_inputs(row, const)
                ev.r, ev.r_out, ev.history_out, ev.left = rn[keep], rn[o], qh[np.ix_(keep, o)].astype(np.float64), game.members[o].astype(np.int64)
            out.append(ev)
        last_out[left] = t; last_in[came] = t; gone |= left & started                 # the game's state after this second
    return out


def _chart_inputs(row, const: dict) -> tuple[np.ndarray, np.ndarray]:
    """(the members' chart inputs (m, len(net.names())) with the game's available players, their pair history (m, m, len(PAIR_HISTORY)))."""
    from nba_depth_chart.chart import priority_inputs
    from nba_depth_chart.replacement import pair_inputs, vacancy_inputs
    v = vacancy_inputs(row.feats, row.roles, row.pairs, row.available, row.members, row.past, const)
    return np.concatenate([priority_inputs(row.feats), v, row.roles], 1), pair_inputs(row.feats, row.roles, row.pairs, const)


def together(Z: np.ndarray, pairs: np.ndarray) -> np.ndarray:
    """(..., sets, len(TOGETHER)): for each set (a row of Z, over n players), the pair inputs ``pairs`` (..., n, n, len(TOGETHER)),
    the same both ways, added over the set's pairs."""
    a, b = np.triu_indices(Z.shape[1], 1)
    return np.einsum("cp,...pf->...cf", (Z[:, a] * Z[:, b]).astype(pairs.dtype), pairs[..., a, b, :])


def _groups(events: list[Event]):
    """For each bench length n and number in k: (every set that could have come in, the inputs (E, n, _NP + len(BASE)), the pair inputs added
    over each set (E, sets, len(TOGETHER)) or None when k is 1, the regimes with a leading 1 (E, 1 + len(REGIMES)), the set that
    came in, the events' places)."""
    by: dict = {}
    for q, e in enumerate(events):
        by.setdefault((len(e.came_in), int(e.came_in.sum())), []).append(q)
    out = []
    for (n, k), qs in sorted(by.items()):
        at = {s: i for i, s in enumerate(combinations(range(n), k))}; Z = E.subsets(n, k); es = [events[q] for q in qs]
        Q = together(Z, np.stack([e.pairs if e.pairs is not None else np.zeros((n, n, len(TOGETHER)), np.float32) for e in es])) if k > 1 else None
        R = np.stack([np.r_[1.0, e.regimes.astype(float)] for e in es])
        out.append((Z, np.stack([e.x() for e in es]), Q, R, np.array([at[tuple(np.flatnonzero(e.came_in).tolist())] for e in es]), np.array(qs)))
    return out


def _players(theta: np.ndarray) -> np.ndarray:
    """The weights of the players' inputs in the order of ``Event.x``: shared, the regimes' copies, the starters' copy."""
    return np.concatenate([theta[:_NP], theta[_NQ:]])


def _utilities(theta: np.ndarray, Z, X, Q, R) -> np.ndarray:
    u = (X @ _players(theta)) @ Z.T
    return u if Q is None else u + np.einsum("ecf,ef->ec", Q, R @ theta[_NP:_NQ].reshape(1 + len(REGIMES), len(TOGETHER)))


def _objective(theta: np.ndarray, groups, n: int, ridge: np.ndarray) -> tuple[float, np.ndarray]:
    """The mean log loss of the sets that came in, plus the ridge, and its gradient."""
    f, g = 0.0, np.zeros_like(theta)
    for Z, X, Q, R, y in groups:
        u = _utilities(theta, Z, X, Q, R); lz = np.logaddexp.reduce(u, axis=1); G = np.exp(u - lz[:, None]); i = np.arange(len(y))
        f += float((lz - u[i, y]).sum()); G[i, y] -= 1.0; gx = np.einsum("en,end->d", G @ Z, X); g[:_NP] += gx[:_NP]; g[_NQ:] += gx[_NP:]
        if Q is not None:
            g[_NP:_NQ] += (R.T @ np.einsum("ecf,ec->ef", Q, G)).ravel()
    return f / n + 0.5 * (ridge * theta) @ theta, g / n + ridge * theta


def ridge_vector(ridge=RIDGE) -> np.ndarray:
    """``ridge[1]`` on the copies (the regimes' and the starters'), ``ridge[0]`` on the shared weights of players and of pairs."""
    return np.where([n.split(":")[0] in REGIMES + ["starter"] for n in NAMES], ridge[1], ridge[0])


@dataclass
class Change:
    weights: np.ndarray                         # (len(NAMES),): the players' shared weights, each regime's copy, the same for pairs, the starters' copy
    constants: dict = field(default_factory=lambda: dict(CONSTANTS))     # the numbers of the walk the inputs were counted with (the chart's)
    dnp_reason_out: bool = True                 # who was available, as the chart's walk had it (``Chart.dnp_reason_out``)
    report: dict = field(default_factory=dict)
    net: object = None                          # ``change_net.ChangeNet``: networks beside the linear score, or None

    def effective(self, regimes) -> np.ndarray:
        """(len(BASE),) the weights at a change of these regimes: the shared weights plus each regime's copy that applies (the starters' copy
        is added in ``scores``)."""
        W = self.weights[:_NP].reshape(1 + len(REGIMES), len(BASE))
        return W[0] + np.asarray(regimes, dtype=float) @ W[1:]

    def effective_pairs(self, regimes) -> np.ndarray:
        """(len(TOGETHER),) the pairs' weights at a change of these regimes."""
        V = self.weights[_NP:_NQ].reshape(1 + len(REGIMES), len(TOGETHER))
        return V[0] + np.asarray(regimes, dtype=float) @ V[1:]

    def scores(self, base: np.ndarray, regimes, net=None) -> np.ndarray:
        """(n,) s_j of a bench of n players with inputs ``base`` (n, len(BASE)) at a change of these regimes. ``net``: for a law with
        networks, (r, r_out, history_out) as ``Event.net_inputs`` gives them."""
        b = np.asarray(base, dtype=np.float64); s = b @ self.effective(regimes) + b[:, _ST] * (b @ self.weights[_NQ:])
        if self.net is not None:
            if net is None:
                raise ValueError("a law with networks needs the chart inputs of the bench and of who left (Event.net_inputs)")
            s = s + self.net.part(b, regimes, *net)
        return s

    def set_chances(self, base: np.ndarray, regimes, k: int, pairs: np.ndarray | None = None, net=None) -> tuple[np.ndarray, np.ndarray]:
        """(every set of k of a bench of n players (sets, n), the chance of each): inputs ``base`` (n, len(BASE)), pair inputs ``pairs``
        (n, n, len(TOGETHER)), none for no pair terms; ``net`` as for ``scores``."""
        Z = E.subsets(len(base), k); u = Z @ self.scores(base, regimes, net)
        if pairs is not None and k > 1:
            u = u + together(Z, np.asarray(pairs, dtype=np.float64)) @ self.effective_pairs(regimes)
        return Z, np.exp(u - np.logaddexp.reduce(u))

    def chances(self, base: np.ndarray, regimes, k: int, pairs: np.ndarray | None = None, net=None) -> np.ndarray:
        """(n,) the chance each of a bench of n players with inputs ``base`` (n, len(BASE)) and pair inputs ``pairs`` is among the k
        who come in; ``net`` as for ``scores``."""
        Z, p = self.set_chances(base, regimes, k, pairs, net)
        return p @ Z

    def blocks(self) -> tuple[np.ndarray, np.ndarray]:
        """The weights by block, for tables that a reader sums: ((len(BLOCKS), len(entry.NAMES)) each block's weights on the entry law's
        inputs, (len(PAIR_BLOCKS), len(TOGETHER)) each block's pair weights). At a change, s_j's part from the entry law's inputs is the
        sum over the blocks that hold: shared, each regime of the change, and starter when j started the game."""
        W = np.vstack([self.weights[:_NP].reshape(1 + len(REGIMES), len(BASE)), self.weights[_NQ:][None]])[:, :len(E.NAMES)]
        return W, self.weights[_NP:_NQ].reshape(1 + len(REGIMES), len(TOGETHER))

    def save(self, path: Path) -> None:
        d = dict(weights=dict(zip(NAMES, self.weights.tolist())), constants={**self.constants, "dnp_reason_out": bool(self.dnp_reason_out)}, report=self.report)
        if self.net is not None:
            from nba_depth_chart.change_net import unlisted_history
            d["net"] = dict(self.net.to_dict(self.report.get("chart")), unlisted_history=dict(
                about="the pair history (pair_history) of two players with no history together, as replacement.pair_rates gives it: by the position "
                      "step (0 guard .. 4 center) of the first, then of the second, when they did not both start the team's last game",
                values=unlisted_history(self.constants).tolist()))
        Path(path).write_text(json.dumps(d, indent=1))

    @staticmethod
    def load(path: Path) -> "Change":
        """Refuses weights whose names are not this code's, or those of a version fitted before the last inputs of ``BASE``, before
        the pair inputs or before the starter copy (to which it gives zero weight on the inputs it lacks), and numbers this code cannot walk with
        (``chart.own_constants``)."""
        from nba_depth_chart.chart import own_constants
        d = json.loads(Path(path).read_text()); names = list(d["weights"]); vals = np.array(list(d["weights"].values()), dtype=np.float64)
        u = np.zeros(len(STARTER))
        if names[-len(STARTER):] == STARTER:
            if names[-len(NAMES) + _NP:-len(STARTER)] != NAMES[_NP:_NQ]:
                raise ValueError(f"{path}: inputs {names} are not this code's {NAMES}: a starter copy without the pair inputs")
            u = vals[-len(STARTER):]; names, vals = names[:-len(STARTER)], vals[:-len(STARTER)]
        pair_names = NAMES[_NP:_NQ]; m = len(names) - len(pair_names) if names[-len(pair_names):] == pair_names else len(names)
        base = [n for n in names[:m] if ":" not in n]
        if base != BASE[:len(base)] or names[:m] != base + [f"{r}:{n}" for r in REGIMES for n in base]:
            raise ValueError(f"{path}: inputs {names} are not this code's {NAMES}, nor those of a version fitted before its last inputs")
        W = np.zeros((1 + len(REGIMES), len(BASE))); W[:, :len(base)] = vals[:m].reshape(1 + len(REGIMES), len(base))
        constants, rule = own_constants(path, d.get("constants", {}))
        net = None
        if "net" in d:
            from nba_depth_chart.change_net import ChangeNet
            net = ChangeNet.from_dict(d["net"], path)
        return Change(np.concatenate([W.ravel(), vals[m:] if m < len(names) else np.zeros(len(pair_names)), u]), constants, rule, d.get("report", {}), net)


def fit(events: list[Event], ridge=RIDGE, constants: dict | None = None, dnp_reason_out: bool = True) -> Change:
    """Exact penalised maximum likelihood from zero. ``constants``, ``dnp_reason_out``: those of the walk the events come from."""
    from scipy.optimize import minimize
    gs = [(Z, X, Q, R, y) for Z, X, Q, R, y, _ in _groups(events)]
    res = minimize(_objective, np.zeros(len(NAMES)), args=(gs, len(events), ridge_vector(ridge)), jac=True, method=E.SOLVER, options=SOLVER_OPTIONS)
    report = dict(n_events=len(events), mean_loss=float(res.fun), converged=bool(res.success), steps=int(res.nit), ridge=list(ridge))
    return Change(res.x, dict(CONSTANTS if constants is None else constants), dnp_reason_out, report)


def score(law: Change, events: list[Event]) -> dict[str, np.ndarray]:
    """Per event: the log loss of the set that came in, and whether it was the most likely set."""
    if law.net is not None:
        from nba_depth_chart import change_net
        return change_net.score(law, events)
    loss, right = np.zeros(len(events)), np.zeros(len(events), bool)
    for Z, X, Q, R, y, qs in _groups(events):
        u = _utilities(law.weights, Z, X, Q, R); lz = np.logaddexp.reduce(u, axis=1); i = np.arange(len(y))
        loss[qs] = lz - u[i, y]; right[qs] = u.argmax(1) == y
    return dict(loss=loss, right=right)

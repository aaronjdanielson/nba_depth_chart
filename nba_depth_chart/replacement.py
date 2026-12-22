"""Who replaces whom: rates from the replacement history, and what they say about tonight's open places.

The idea is lineup_inference's (nba_substitutions): a directed rate at which j comes in when i goes out. Two things differ. The
rate uses earlier games only, and it is an input to the fitted chart, which weighs it against everything else known about j.

Three histories speak to who starts when i is missing: who takes i's place during games (by far the most evidence), whose place i
takes, and who started the earlier games i missed.

Two more inputs come from the theory in docs/theory. Pairs: two players who stand behind one another on the depth chart
seldom start together, whoever is missing (``pair_rates``). Contexts: what the team did in its earlier games with the same
core players available (``like_context``).

Two more from the sprint of December 2026: who stands directly behind the missing starters on the depth chart (``edges``), and a
regular starter's first game back from an absence (``first_game_back``).

Every function takes the chart's fixed numbers (``const``, ``Chart.constants``); the default, ``CONSTANTS``, holds those of every
chart fitted before 22 December 2026."""
from __future__ import annotations

import numpy as np

from nba_depth_chart.games import GAME_SCORE, HEIGHT_IN, POSITIONS, T_REG
from nba_depth_chart.history import FEATURES, HALF_S, MARGIN_CLIP, PAIR_STATS, WALK, nearness

_F = {f: k for k, f in enumerate(FEATURES)}; _P = {p: k for k, p in enumerate(PAIR_STATS)}
# Chance that a given player on the bench takes the place of one who goes out, by steps between their listed positions
# (guard, guard-forward, forward, forward-center, center); every substitution of 2018-19 to 2023-24.
LEAGUE_FILL = np.array([0.2234, 0.1592, 0.0864, 0.0367, 0.0238])
PRIOR_OPENINGS, PRIOR_GAMES = 3.0, 3.0
VACANCY = ["place_open", "fills_missing", "filled_by_missing", "starts_gained_missing", "starts_gained_returning", "starts_like_context", "first_game_back",
           "behind_missing"]
PAIR_HISTORY = ["depth_edge_starters", "depth_edge_other", "conflict", "lift"]    # the chart's inputs for two players of a five
APART_S = 600.0                                 # seconds added to the time a pair could have shared: ten minutes, chosen on 2023-24
CORE, CONTEXT_FADE, CONTEXT_PRIOR, CONTEXT_FLOOR = 8, 0.98, 1.0, 1e-4
BACK_GAMES, BACK_PRIOR = 10, 1.0                # a returning starter's start rate: the last ten games before the absence, one game toward zero
# The fixed numbers of the walk and of the replacement, pair, context, return, recent-play, last-game and five inputs: saved with a
# chart's weights, so that a reader need not copy them, and the code computes with a chart's own. A chart saved without one of them
# was fitted with the value here. Those in FIXED cannot differ from the code's; the rest a chart may set for itself.
CONSTANTS = dict(league_fill=LEAGUE_FILL.tolist(), prior_openings=PRIOR_OPENINGS, prior_games=PRIOR_GAMES, positions=POSITIONS, near_step=WALK["near_step"],
                 apart_seconds=APART_S, game_seconds=T_REG, core=CORE, context_fade=CONTEXT_FADE, context_prior=CONTEXT_PRIOR, context_floor=CONTEXT_FLOOR,
                 back_games=BACK_GAMES, back_prior=BACK_PRIOR, game_score=GAME_SCORE, game_score_rate=WALK["game_score_rate"],
                 game_score_minutes=WALK["game_score_minutes"], plus_minus_minutes=WALK["plus_minus_minutes"], play_games=WALK["play_games"],
                 clock_games=WALK["clock_games"], clock_prior_games=WALK["clock_prior_games"], pair_fade=WALK["pair_fade"], pair_season=WALK["pair_season"],
                 height_in=list(HEIGHT_IN), half_second=HALF_S, margin_clip=MARGIN_CLIP)
FIXED = ("positions", "game_seconds", "game_score", "height_in", "half_second", "margin_clip")


def rates(pairs: np.ndarray, roles: np.ndarray, const: dict = CONSTANTS) -> dict[str, np.ndarray]:
    """(m, m) arrays for (i out, j in):

    fill            chance that j takes i's place when i goes out and j is on the bench, pulled toward the league's rate for
                    players that many positions apart by three openings
    starts_without  share of the games without i that j started, pulled toward zero by three games
    starts_gained   that share less j's share with i available, weighed by the evidence, g / (g + 3); zero without either
    plays_more      chance that i plays longer than j"""
    s = lambda name: pairs[..., _P[name]]                                                                                    # noqa: E731
    k = roles[:, :5] @ np.arange(5.0); steps = np.rint(np.abs(k[:, None] - k[None, :])).astype(int); po, pg = const["prior_openings"], const["prior_games"]
    fill = (s("fills") + po * np.asarray(const["league_fill"], dtype=np.float64)[steps]) / (s("openings") + po)
    g, h = s("games_without"), s("games_with"); without = s("start_without") / (g + pg)
    gained = np.where(h > 0, without - g / (g + pg) * s("start_with") / np.maximum(h, 1e-12), 0.0)
    return dict(fill=fill, starts_without=without, starts_gained=gained, plays_more=(s("i_more") + 1.0) / (s("compared") + 2.0))


def pair_rates(pairs: np.ndarray, roles: np.ndarray, const: dict = CONSTANTS) -> dict[str, np.ndarray]:
    """(m, m) symmetric arrays with a zero diagonal, for two players i and j of a team. With T the seconds they were on court
    together, s_ij the seconds of j in games both were available, and apart_ij = 1 - T / (s_ij + APART_S), the share of j's
    time spent without i:

    depth_edge  apart_ij * fill_ij * plays_more_ij, plus the same with i and j exchanged: j is behind i on the depth chart when
                j is seldom on court with i, takes i's place when i goes out, and plays less (docs/theory, the depth edge)
    conflict    closeness of their positions times apart_ij + apart_ji: alike and seldom together
    lift        log of (T + APART_S) / (E + APART_S), E the seconds together expected if each played their seconds without
                regard to the other, s_ij * s_ji / (T_REG * games compared); positive for two who play together

    A pair with no history has apart = 1, the league's fill and plays_more = 1/2: depth_edge = LEAGUE_FILL[steps], conflict = twice the
    closeness, lift = 0."""
    s = lambda name: pairs[..., _P[name]]                                                                                    # noqa: E731
    r = rates(pairs, roles, const); together, seconds, games = s("together"), s("seconds"), s("compared"); apart, edge = _apart_edge(pairs, r, const)
    a = const["apart_seconds"]; expected = np.where(games > 0, seconds * seconds.T / np.maximum(const["game_seconds"] * games, 1e-9), 0.0)
    lift = np.log((together + a) / (expected + a))
    out = dict(depth_edge=edge + edge.T, conflict=nearness(roles, const["near_step"]) * (apart + apart.T), lift=0.5 * (lift + lift.T))
    for v in out.values():
        np.fill_diagonal(v, 0.0)
    return out


def _apart_edge(pairs: np.ndarray, r: dict[str, np.ndarray], const: dict = CONSTANTS) -> tuple[np.ndarray, np.ndarray]:
    """(apart, edge), (m, m) each, as ``pair_rates`` and ``edges`` define them; ``r``: ``rates``."""
    apart = 1.0 - pairs[..., _P["together"]] / (pairs[..., _P["seconds"]] + const["apart_seconds"])
    return apart, apart * r["fill"] * r["plays_more"]


def edges(pairs: np.ndarray, roles: np.ndarray, const: dict = CONSTANTS) -> np.ndarray:
    """(m, m) how far j stands behind i on the depth chart, for (i, j): apart_ij * fill_ij * plays_more_ij, as in ``pair_rates`` but
    in one direction only; zero on the diagonal."""
    edge = _apart_edge(pairs, rates(pairs, roles, const), const)[1]; np.fill_diagonal(edge, 0.0)
    return edge


def first_game_back(past: np.ndarray | None, available: np.ndarray, const: dict = CONSTANTS) -> np.ndarray:
    """(m,) for a player available tonight who was not available for the team's last complete game, but was for an earlier one
    of this season: the starts in his last (at most) BACK_GAMES available games before the absence, over their number plus
    BACK_PRIOR. Zero for anyone else (a player new to the team has no games before the absence), and without ``past``
    (``Row.past``)."""
    out = np.zeros(len(available))
    if past is None or not len(past):
        return out
    there, began = past[..., 0], past[..., 1]
    for j in np.flatnonzero(np.asarray(available, dtype=bool) & ~there[-1]):
        first = len(past) - 1                                                                      # the first game of the absence
        while first > 0 and not there[first - 1, j]:
            first -= 1
        before = np.flatnonzero(there[:first, j])[-int(const["back_games"]):]
        if len(before):
            out[j] = began[before, j].sum() / (len(before) + const["back_prior"])
    return out


def pair_inputs(feats: np.ndarray, roles: np.ndarray, pairs: np.ndarray, const: dict = CONSTANTS) -> np.ndarray:
    """(m, m, len(PAIR_HISTORY)) symmetric: the depth edge of two who both started the team's last game, the depth edge of any
    other pair, conflict and lift. The chart sums each over the ten pairs of a five."""
    r = pair_rates(pairs, roles, const); s = feats[:, _F["prev_started"]] > 0; both = np.outer(s, s)
    return np.stack([r["depth_edge"] * both, r["depth_edge"] * ~both, r["conflict"], r["lift"]], axis=-1)


def like_context(feats: np.ndarray, members: np.ndarray, available: np.ndarray, past: np.ndarray | None, const: dict = CONSTANTS) -> np.ndarray:
    """(m,) how much more often each player started the team's earlier games of this season that were like tonight's than they
    started all of them.

    A game's context is which of the team's core could play: the CORE listed players with the most minutes a game (long average,
    ties to the smaller id), available tonight or not. An earlier game counts with weight exp(-d) * CONTEXT_FADE ** age: d core
    players whose availability then differs from tonight's, age complete games since (0 for the last one); below CONTEXT_FLOOR it
    is left out. With n the weighted games the player was available for and k those they started, the input is
    n / (n + CONTEXT_PRIOR) * (k / n - local_rate), and zero when n is zero. ``past``: ``Row.past``."""
    m = len(available)
    if past is None or not len(past):
        return np.zeros(m)
    av = np.asarray(available, dtype=bool); core = np.lexsort((np.asarray(members), -feats[:, _F["minutes_long"]]))[:int(const["core"])]
    there, began = past[..., 0], past[..., 1]
    w = np.exp(-(there[:, core] != av[core]).sum(1, dtype=float)) * const["context_fade"] ** np.arange(len(past) - 1.0, -1.0, -1.0)
    w = np.where(w >= const["context_floor"], w, 0.0); k, n = w @ began, w @ there
    return np.where(n > 0, n / (n + const["context_prior"]) * (k / np.maximum(n, 1e-12) - feats[:, _F["local_rate"]]), 0.0)


def vacancy_inputs(feats: np.ndarray, roles: np.ndarray, pairs: np.ndarray, available: np.ndarray, members: np.ndarray | None = None,
                   past: np.ndarray | None = None, const: dict = CONSTANTS) -> np.ndarray:
    """(m, len(VACANCY)) for each player j and tonight's available set. A starter is missing if they started the team's last game
    and are not available; a player is back if they are available after missing a game (weight: their recent start rate).

    place_open              j did not start the last game and a starter is missing
    fills_missing           and then: log chance that j takes the place of the missing (mean over them)
    filled_by_missing       and then: log chance that the missing take j's place
    starts_gained_missing   how much more often j started without the missing (sum over them)
    starts_gained_returning how much more often j started without those who are back: what j may now lose
    starts_like_context     how much more often j started the earlier games like tonight's (``like_context``); zero without ``past``
    first_game_back         a starter's first game back (``first_game_back``); zero without ``past``
    behind_missing          how far j stands behind the missing on the depth chart: the sum over them of ``edges``; whether or not j
                            started the last game"""
    av = np.asarray(available, dtype=bool); r = rates(pairs, roles, const); prev = feats[:, _F["prev_started"]] > 0
    missing = prev & ~av; n = missing.sum(); bench = (~prev & (n > 0)).astype(float); w = missing / max(n, 1)
    back = feats[:, _F["returning"]] * feats[:, _F["start_short"]] * av
    gained = r["starts_gained"].copy(); np.fill_diagonal(gained, 0.0); edge = _apart_edge(pairs, r, const)[1]; np.fill_diagonal(edge, 0.0)
    return np.stack([bench, bench * np.log(np.maximum(w @ r["fill"], 1e-6)), bench * np.log(np.maximum(r["fill"] @ w, 1e-6)), missing @ gained, back @ gained,
                     like_context(feats, np.arange(len(av)) if members is None else members, av, past, const), first_game_back(past, av, const),
                     missing.astype(float) @ edge], axis=1)

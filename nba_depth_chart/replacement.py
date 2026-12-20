"""Who replaces whom: rates from the replacement history, and what they say about tonight's open places.

The idea is lineup_inference's (nba_substitutions): a directed rate at which j comes in when i goes out. Two things differ. The
rate uses earlier games only, and it is an input to the fitted chart, which weighs it against everything else known about j.

Three histories speak to who starts when i is missing: who takes i's place during games (by far the most evidence), whose place i
takes, and who started the earlier games i missed."""
from __future__ import annotations

import numpy as np

from nba_depth_chart.history import FEATURES, PAIR_STATS

_F = {f: k for k, f in enumerate(FEATURES)}; _P = {p: k for k, p in enumerate(PAIR_STATS)}
# Chance that a given player on the bench takes the place of one who goes out, by steps between their listed positions
# (guard, guard-forward, forward, forward-center, center); every substitution of 2018-19 to 2023-24.
LEAGUE_FILL = np.array([0.2234, 0.1592, 0.0864, 0.0367, 0.0238])
PRIOR_OPENINGS, PRIOR_GAMES = 3.0, 3.0
VACANCY = ["place_open", "fills_missing", "filled_by_missing", "starts_gained_missing", "starts_gained_returning"]


def rates(pairs: np.ndarray, roles: np.ndarray) -> dict[str, np.ndarray]:
    """(m, m) arrays for (i out, j in):

    fill            chance that j takes i's place when i goes out and j is on the bench, pulled toward the league's rate for
                    players that many positions apart by three openings
    starts_without  share of the games without i that j started, pulled toward zero by three games
    starts_gained   that share less j's share with i available, weighed by the evidence, g / (g + 3); zero without either
    plays_more      chance that i plays longer than j"""
    s = lambda name: pairs[..., _P[name]]                                                                                    # noqa: E731
    k = roles[:, :5] @ np.arange(5.0); steps = np.rint(np.abs(k[:, None] - k[None, :])).astype(int)
    fill = (s("fills") + PRIOR_OPENINGS * LEAGUE_FILL[steps]) / (s("openings") + PRIOR_OPENINGS)
    g, h = s("games_without"), s("games_with"); without = s("start_without") / (g + PRIOR_GAMES)
    gained = np.where(h > 0, without - g / (g + PRIOR_GAMES) * s("start_with") / np.maximum(h, 1e-12), 0.0)
    return dict(fill=fill, starts_without=without, starts_gained=gained, plays_more=(s("i_more") + 1.0) / (s("compared") + 2.0))


def vacancy_inputs(feats: np.ndarray, roles: np.ndarray, pairs: np.ndarray, available: np.ndarray) -> np.ndarray:
    """(m, len(VACANCY)) for each player j and tonight's available set. A starter is missing if they started the team's last game
    and are not available; a player is back if they are available after missing a game (weight: their recent start rate).

    place_open              j did not start the last game and a starter is missing
    fills_missing           and then: log chance that j takes the place of the missing (mean over them)
    filled_by_missing       and then: log chance that the missing take j's place
    starts_gained_missing   how much more often j started without the missing (sum over them)
    starts_gained_returning how much more often j started without those who are back: what j may now lose"""
    av = np.asarray(available, dtype=bool); r = rates(pairs, roles); prev = feats[:, _F["prev_started"]] > 0
    missing = prev & ~av; n = missing.sum(); bench = (~prev & (n > 0)).astype(float); w = missing / max(n, 1)
    back = feats[:, _F["returning"]] * feats[:, _F["start_short"]] * av
    gained = r["starts_gained"].copy(); np.fill_diagonal(gained, 0.0)
    return np.stack([bench, bench * np.log(np.maximum(w @ r["fill"], 1e-6)), bench * np.log(np.maximum(r["fill"] @ w, 1e-6)), missing @ gained, back @ gained], axis=1)

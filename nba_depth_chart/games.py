"""Games, rosters and on-court matrices, from the hub's tables. Pure functions over the frames ``hub.py`` reads."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

PERIODS, PERIOD_S = 4, 720
T_REG = PERIODS * PERIOD_S                      # regulation seconds; overtime is not used
POSITIONS = ["PG", "SG", "SF", "PF", "C"]
POSITION_INDEX = {"G": 0, "G-F": 1, "F-G": 1, "F": 2, "F-C": 3, "C-F": 3, "C": 4}     # the league's labels
DEFAULT_POSITION = 2                            # no listing: a small forward
HEIGHT_IN = (78.2, 3.3)                         # centre and scale of the height feature; fixed, so a new listing moves nobody else


def season_of(game_id: str) -> int:
    """End year of the season a game id belongs to (0022400001 -> 2025)."""
    return 2001 + int(game_id[3:5])


def rosters(box: pd.DataFrame, inactives: pd.DataFrame) -> pd.DataFrame:
    """game_id, team_id, player_id, available, starter_box: the box score, then the official inactive list, which wins.

    An available player who did not play (a coach's decision) is available; a player the box score marks as not dressed or
    inactive is not."""
    note = box.COMMENT.fillna("").str.strip().str.upper()
    out = note.str.startswith(("DND", "NWT", "INACTIVE")) & ~(box.MIN.fillna(0) > 0)
    a = pd.DataFrame(dict(game_id=box.GAME_ID, team_id=box.TEAM_ID, player_id=box.PERSON_ID, available=~out,
                          starter_box=box.POSITION.fillna("").str.strip() != ""))
    b = pd.DataFrame(dict(game_id=inactives.GAME_ID, team_id=inactives.TEAM_ID, player_id=inactives.PERSON_ID, available=False, starter_box=False))
    r = pd.concat([a, b], ignore_index=True).drop_duplicates(["game_id", "team_id", "player_id"], keep="last")
    return r.astype({"team_id": "int64", "player_id": "int64"}).sort_values(["game_id", "team_id", "player_id"]).reset_index(drop=True)


def court_matrix(start: np.ndarray, end: np.ndarray, player: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """((T_REG, n) on court, (n,) sorted player ids) from one team-game's stints in game seconds, rounded half up."""
    players, col = np.unique(np.asarray(player, dtype=np.int64), return_inverse=True)
    X = np.zeros((T_REG, len(players)), dtype=bool)
    a = np.floor(np.asarray(start, dtype=float) + 0.5).astype(int)
    b = np.minimum(np.floor(np.asarray(end, dtype=float) + 0.5).astype(int), T_REG)
    for s, e, j in zip(a, b, col):
        if s < T_REG:
            X[s:e, j] = True
    return X, players


def complete(X: np.ndarray, n_periods: int) -> bool:
    """Five players on court in every second of a game that reached the fourth quarter."""
    return n_periods >= PERIODS and bool((X.sum(1) == 5).all())


def inches(height: str | None) -> float:
    m = re.match(r"^(\d+)-(\d+)$", str(height or ""))
    return 12.0 * int(m[1]) + int(m[2]) if m else np.nan


class Listings:
    """Position and height of a player as listed at or before a season."""

    def __init__(self, seasons: pd.DataFrame, directory: pd.DataFrame):
        """``seasons``: player_id, season, position, height per season; ``directory``: today's values, used before any listing.
        A value a listing lacks is the one before it."""
        d = pd.concat([directory.assign(season=0), seasons], ignore_index=True).sort_values(["player_id", "season"], kind="stable")
        d["height_in"] = d.height.map(inches)
        d[["position", "height_in"]] = d.groupby("player_id")[["position", "height_in"]].ffill()
        self._by: dict[int, list[tuple[int, str, float]]] = {}
        for r in d.itertuples(index=False):
            self._by.setdefault(int(r.player_id), []).append((int(r.season), r.position, float(r.height_in)))

    def role(self, player_id: int, season: int) -> np.ndarray:
        """(6,) the five positions as 0/1 and the scaled height."""
        rows = [r for r in self._by.get(int(player_id), []) if r[0] <= season]
        _, pos, h = rows[-1] if rows else (0, None, np.nan)
        v = np.zeros(6); v[POSITION_INDEX.get(pos, DEFAULT_POSITION)] = 1.0
        v[5] = 0.0 if np.isnan(h) else (h - HEIGHT_IN[0]) / HEIGHT_IN[1]
        return v

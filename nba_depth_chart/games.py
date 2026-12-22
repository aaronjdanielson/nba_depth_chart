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
# Hollinger's game score: a player's box score line in one number (points, shots made and missed, rebounds, assists, steals,
# blocks, fouls, turnovers)
GAME_SCORE = dict(PTS=1.0, FGM=0.4, FGA=-0.7, FTM=0.4, FTA=-0.4, OREB=0.7, DREB=0.3, AST=0.7, STL=1.0, BLK=0.7, PF=-0.4, TOV=-1.0)
PLAY = ["minutes", "game_score", "plus_minus"]  # what ``rosters`` takes from the box score of an available player
MAX_MINUTES = 70.0                              # more than any player has played in one game (69, in five overtimes): a box line
                                                # outside [0, MAX_MINUTES] is a recording error, and its numbers are not used
OUT_NOTES = ("DND", "NWT", "INACTIVE")          # box score notes of a player who could not play: did not dress, not with the team, inactive


def season_of(game_id: str) -> int:
    """End year of the season a game id belongs to (0022400001 -> 2025)."""
    return 2001 + int(game_id[3:5])


def rosters(box: pd.DataFrame, inactives: pd.DataFrame, dnp_reason_out: bool = False) -> pd.DataFrame:
    """game_id, team_id, player_id, available, starter_box, and ``PLAY``: the box score, then the official inactive list, which wins.

    A player the box score marks as not dressed, not with the team or inactive is not available. With ``dnp_reason_out`` (the charts
    fitted from 21 December 2026), neither is one it marks DNP for a reason other than the coach's decision: injury or illness, rest,
    suspension, personal reasons, a trade (the rows the hub's game_roster_status marks dnp with such a reason). Without it, as in the
    charts fitted before, any DNP is the coach's decision. A player who did not play by the coach's decision is available, and so is
    anyone who played, whatever the note. ``PLAY``: minutes, game score and plus-minus of an available player (a number the box score
    lacks is zero), nan for one who is not available, and for a line whose minutes are outside [0, ``MAX_MINUTES``]."""
    note = box.COMMENT.fillna("").str.strip().str.upper(); out = note.str.startswith(OUT_NOTES)
    if dnp_reason_out:
        out |= note.str.startswith("DNP") & ~note.str.contains("COACH")
    out &= ~(box.MIN.fillna(0) > 0)
    num = lambda c: pd.to_numeric(box[c], errors="coerce").fillna(0.0)                                                    # noqa: E731
    a = pd.DataFrame(dict(game_id=box.GAME_ID, team_id=box.TEAM_ID, player_id=box.PERSON_ID, available=~out,
                          starter_box=box.POSITION.fillna("").str.strip() != "", minutes=num("MIN"),
                          game_score=sum(w * num(c) for c, w in GAME_SCORE.items()), plus_minus=num("PLUS_MINUS")))
    a.loc[~a.minutes.between(0.0, MAX_MINUTES).to_numpy(), PLAY] = np.nan
    b = pd.DataFrame(dict(game_id=inactives.GAME_ID, team_id=inactives.TEAM_ID, player_id=inactives.PERSON_ID, available=False, starter_box=False))
    r = pd.concat([a, b.assign(**dict.fromkeys(PLAY, np.nan))], ignore_index=True).drop_duplicates(["game_id", "team_id", "player_id"], keep="last")
    r.loc[~r.available.astype(bool), PLAY] = np.nan
    return r.astype({"team_id": "int64", "player_id": "int64", "available": bool}).sort_values(["game_id", "team_id", "player_id"]).reset_index(drop=True)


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

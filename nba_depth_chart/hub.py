"""The only module that reads the hub (portal_pivot_db). Every table read here is listed
under [[reads]] in spoke.toml, where the hub checks that it exists.

Nothing here reads another spoke's results: the rotation model reads this spoke, so a read the other way would be a cycle."""
from __future__ import annotations

import os
import sqlite3
from pathlib import Path

import pandas as pd

from nba_depth_chart.games import season_of

DB_DIR = Path(os.environ.get("PORTAL_DB_DIR", "~/Dropbox/portal_pivot_db/db")).expanduser()
# where this spoke writes everything it produces (it holds no data itself)
OUT = Path(os.environ.get("PORTAL_HANDOFF_DIR", "~/Dropbox/portal_pivot_db/data/handoff")).expanduser() / "nba_depth_chart"
STANDARD = DB_DIR.parent / "data" / "standard"
FIRST_SEASON = 2019                             # 2018-19: the first season with inactive lists and stints throughout


def connect(db: str) -> sqlite3.Connection:
    """Read-only connection to one hub database (<PORTAL_DB_DIR>/<db>.db)."""
    path = DB_DIR / f"{db}.db"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing (set PORTAL_DB_DIR to the hub's db directory)")
    return sqlite3.connect(f"file:{path}?mode=ro", timeout=120, uri=True)


def _sql(query: str, params=()) -> pd.DataFrame:
    with connect("nba") as con:
        return pd.read_sql(query, con, params=list(params))


POSTSEASON = ("004", "005")                     # the first digits of playoff and play-in game ids (never preseason 001, nor the NBA Cup final 006)


def _games(postseason=()) -> tuple[str, list]:
    """(the condition on games, its parameters before the two dates): regular-season games, and the play-in and playoff games of
    the seasons ``postseason`` names (end years)."""
    yy = [f"{int(s) - 2001:02d}" for s in postseason]
    more = f" or (substr(GAME_ID, 1, 3) in ({', '.join(repr(p) for p in POSTSEASON)}) and substr(GAME_ID, 4, 2) in ({', '.join('?' * len(yy))}))" if yy else ""
    return f"(GAME_ID like '002%'{more}) and GAME_DATE >= ? and GAME_DATE < ?", yy


def games(before: str, postseason=()) -> pd.DataFrame:
    """Regular-season games played before a date, and the play-in and playoff games of the seasons ``postseason`` names (end years):
    game_id, game_date, home_team_id, away_team_id, home_pts, away_pts (nan if not known), season (end year)."""
    w, yy = _games(postseason)
    g = _sql(f"select GAME_ID game_id, GAME_DATE game_date, HOME_TEAM_ID home_team_id, AWAY_TEAM_ID away_team_id, HOME_PTS home_pts, AWAY_PTS away_pts "
             f"from games where {w}", (*yy, f"{FIRST_SEASON - 1}-09-01", before))
    g["season"] = g.game_id.map(season_of); g["game_date"] = pd.to_datetime(g.game_date)
    g[["home_pts", "away_pts"]] = g[["home_pts", "away_pts"]].apply(pd.to_numeric, errors="coerce").astype(float)
    return g.sort_values(["game_date", "game_id"]).reset_index(drop=True)


def roster_rows(before: str, postseason=()) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(box score rows, official inactive rows) of the games ``games`` returns. The box score's numbers are those of
    ``games.GAME_SCORE``, minutes and plus-minus."""
    w, yy = _games(postseason); span = (*yy, f"{FIRST_SEASON - 1}-09-01", before); which = f"GAME_ID in (select GAME_ID from games where {w})"
    return (_sql(f"select GAME_ID, TEAM_ID, PERSON_ID, POSITION, COMMENT, MIN, PTS, FGM, FGA, FTM, FTA, OREB, DREB, AST, STL, BLK, PF, TOV, PLUS_MINUS "
                 f"from box_players where {which}", span),
            _sql(f"select GAME_ID, TEAM_ID, PERSON_ID from game_inactives where {which}", span))


def stints(season: int) -> pd.DataFrame:
    """game_id, team_id, player_id, period, start_time, end_time (game seconds) of one season."""
    d = pd.read_parquet(stints_path(season), columns=["source_game_id", "source_team_id", "source_player_id", "period", "start_time", "end_time"])
    return d.rename(columns=lambda c: c.removeprefix("source_"))


def stints_path(season: int) -> Path:
    return STANDARD / "player_stints" / "NBA" / f"{season}.parquet"


ACTIONS = DB_DIR.parent / "data" / "nba" / "pbp" / "00"          # the hub's PlayByPlayV3 actions, one file a season (end year)


def actions(season: int, types: tuple[str, ...] = ("Foul", "Ejection"), postseason: bool = False) -> pd.DataFrame:
    """The PlayByPlayV3 actions of one season's regular-season games in regulation (with ``postseason``, its play-in and playoff
    games too), of the types named: GAME_ID, actionNumber, period, clock (ISO, as ``PT10M43.00S``), teamId, personId, playerName,
    actionType, subType, description."""
    d = pd.read_parquet(ACTIONS / f"{season}.parquet", columns=["GAME_ID", "actionNumber", "period", "clock", "teamId", "personId", "playerName", "actionType",
                                                                 "subType", "description"], filters=[("actionType", "in", list(types))])
    return d[d.GAME_ID.str.startswith(("002", *POSTSEASON) if postseason else "002") & (d.period <= 4)].reset_index(drop=True)


def scores(season: int, postseason: bool = False) -> pd.DataFrame:
    """Every PlayByPlayV3 action of one season's regular-season games in regulation (with ``postseason``, its play-in and playoff
    games too), for the score: GAME_ID, actionNumber, period, clock, teamId, location ("h" for the home team's actions, "v" for the
    visitors'), scoreHome, scoreAway (set on scoring actions)."""
    d = pd.read_parquet(ACTIONS / f"{season}.parquet", columns=["GAME_ID", "actionNumber", "period", "clock", "teamId", "location", "scoreHome", "scoreAway"])
    return d[d.GAME_ID.str.startswith(("002", *POSTSEASON) if postseason else "002") & (d.period <= 4)].reset_index(drop=True)


def listings() -> tuple[pd.DataFrame, pd.DataFrame]:
    """(per season, today's directory): player_id, season, position, height as listed."""
    a = _sql("select source_player_id player_id, season, position, height from players where league_id = 'NBA' and season >= 2014 and bio_source is not null")
    b = _sql("select PERSON_ID player_id, LEAGUE_ID, POSITION position, HEIGHT height from player_directory where LEAGUE_ID in ('00', '20') "
             "order by LEAGUE_ID, PERSON_ID").drop_duplicates("player_id").drop(columns="LEAGUE_ID")
    return a.astype({"player_id": "int64", "season": "int64"}), b.astype({"player_id": "int64"})


def names() -> dict[int, str]:
    d = _sql("select PERSON_ID, PLAYER_FIRST_NAME f, PLAYER_LAST_NAME l from player_directory order by LEAGUE_ID desc")
    return {int(r.PERSON_ID): f"{r.f or ''} {r.l or ''}".strip() for r in d.itertuples(index=False)}

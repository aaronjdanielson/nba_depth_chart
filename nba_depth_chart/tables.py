"""The results as tables, all of them from one pass through the games.

history        one row per game, team and listed player: what was known before the game and the chart's forecast of the starters
current        one row per team and player on the list of the team's last game: the same, before the team's next game
replacements   one row per team and ordered pair (who is out, who comes in), before the team's next game

In ``current`` and ``replacements`` the available players are those of the team's last game. The opponent is not known, so its
terms are left out. A player who has changed teams since is on the old team's list until they are listed by the new one."""
from __future__ import annotations

import numpy as np
import pandas as pd

from nba_depth_chart.chart import Chart, priority_inputs, projected_build
from nba_depth_chart.games import HEIGHT_IN, POSITIONS
from nba_depth_chart.history import FEATURES, PAIR_STATS, History, Row
from nba_depth_chart.replacement import VACANCY, rates, vacancy_inputs

KEYS = {"history": ["game_id", "team_id", "person_id"], "current": ["team_id", "person_id"], "replacements": ["team_id", "out_person_id", "in_person_id"]}


def start_probabilities(chart: Chart, r: Row, available: np.ndarray, opponent_build=None) -> np.ndarray:
    """(m,) chance that each member starts when exactly ``available`` can play; nan without five of them."""
    if available.sum() < 5:
        return np.full(len(available), np.nan)
    lp, Z = chart.log_probs(chart.scores(r.feats, r.roles, r.pairs, available, opponent_build), r.roles, available)
    return np.exp(lp) @ Z


def _player_columns(chart: Chart, r: Row) -> dict:
    p = r.roles[:, :5].argmax(1)
    return {**{f: r.feats[:, k] for k, f in enumerate(FEATURES)}, "position": [POSITIONS[k] for k in p], "height_in": r.roles[:, 5] * HEIGHT_IN[1] + HEIGHT_IN[0],
            "priority": priority_inputs(r.feats) @ chart.priority}


def history_table(chart: Chart, rows: list[Row]) -> pd.DataFrame:
    builds = {(r.game_id, r.team_id): projected_build(r.feats, r.roles, r.available) for r in rows if r.available.any()}; out = []
    for r in rows:
        v = vacancy_inputs(r.feats, r.roles, r.pairs, r.available); known = r.started is not None
        out.append(pd.DataFrame(dict(game_id=r.game_id, team_id=r.team_id, person_id=r.members, game_date=r.date, season=r.season, opponent_team_id=r.opponent,
                                     available=r.available, started=pd.array(r.started if known else [None] * len(r.members), dtype="boolean"), **_player_columns(chart, r),
                                     **{n: v[:, k] for k, n in enumerate(VACANCY)}, p_start=start_probabilities(chart, r, r.available, builds.get((r.game_id, r.opponent))))))
    return pd.concat(out, ignore_index=True)


def next_rows(history: History, rows: list[Row]) -> list[Row]:
    """What is known before every team's next game, over the list of its last one (teams of the latest season)."""
    last = {r.team_id: r for r in rows}; season = max(r.season for r in rows); out = []
    for t, r in sorted(last.items()):
        if r.season == season:
            F, R, P = history.before(t, season, r.members); out.append(Row(r.game_id, t, 0, season, r.date, r.members, r.available, F, R, P))
    return out


def current_tables(chart: Chart, rows: list[Row]) -> tuple[pd.DataFrame, pd.DataFrame]:
    cur, rep = [], []
    for r in rows:
        everyone = np.ones(len(r.members), bool); p = start_probabilities(chart, r, r.available)
        cur.append(pd.DataFrame(dict(team_id=r.team_id, person_id=r.members, last_game_id=r.game_id, last_game_date=r.date, season=r.season, available_last_game=r.available,
                                     **_player_columns(chart, r), p_start=p, p_start_all_available=start_probabilities(chart, r, everyone))))
        m = len(r.members); i, j = (x.ravel() for x in np.meshgrid(range(m), range(m), indexing="ij")); k = i != j; i, j = i[k], j[k]
        without = np.full((m, m), np.nan)
        for a in np.flatnonzero(r.available):                                                      # the chart again with one more player missing
            left = r.available.copy(); left[a] = False; without[a] = start_probabilities(chart, r, left)
        rt = rates(r.pairs, r.roles)
        rep.append(pd.DataFrame(dict(team_id=r.team_id, out_person_id=r.members[i], in_person_id=r.members[j], last_game_id=r.game_id, last_game_date=r.date, season=r.season,
                                     **{n: v[i, j] for n, v in rt.items()}, p_start_in=p[j], p_start_in_without_out=without[i, j],
                                     **{s: r.pairs[i, j, q] for q, s in enumerate(PAIR_STATS)})))
    return pd.concat(cur, ignore_index=True), pd.concat(rep, ignore_index=True)


def check(tables: dict[str, pd.DataFrame]) -> None:
    """Keys are unique and the chances of a team's available players add up to five."""
    for name, d in tables.items():
        if d.duplicated(KEYS[name]).any():
            raise ValueError(f"{name}: repeated keys")
    for name, by in (("history", ["game_id", "team_id"]), ("current", ["team_id"])):
        s = tables[name].groupby(by).p_start.agg(lambda x: x.sum(min_count=1)).dropna()
        if (s - 5).abs().max() > 1e-6:
            raise ValueError(f"{name}: chances to start do not add up to five")

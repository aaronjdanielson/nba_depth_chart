"""The results as tables, all of them from one pass through the games.

history        one row per game, team and listed player: what was known before the game and the chart's forecast of the starters
history_pairs  one row per game, team and pair of its available players: the chart's inputs for the pair, before the game
current        one row per team and player on the list of the team's last game: the same, before the team's next game
replacements   one row per team and ordered pair (who is out, who comes in), before the team's next game

In ``current`` and ``replacements`` the available players are those of the team's last game. The opponent is not known, so its
terms are left out. A player who has changed teams since is on the old team's list until they are listed by the new one.

The tables carry the inputs of the chart they are written with: its features and vacancy inputs. A chart fitted before an input
existed has no column for it, and one fitted before the pair's own history none of ``history_pairs``: its tables are the ones it
wrote then. The rows must come from a walk with the chart's own rule of who was available and its own numbers
(``build.Inputs.walk``).

The terms of the whole five need no column of their own: a reader has them from ``position``, ``height_in`` and ``prev_started``,
and from which fives started the season's earlier games (``started`` in the earlier rows of ``history``)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from nba_depth_chart.chart import Chart, five_context, priority_inputs, projected_build
from nba_depth_chart.games import HEIGHT_IN, POSITIONS
from nba_depth_chart.history import PAIR_STATS, History, Row
from nba_depth_chart.replacement import CONSTANTS, PAIR_HISTORY, VACANCY, pair_inputs, pair_rates, rates, vacancy_inputs

KEYS = {"history": ["game_id", "team_id", "person_id"], "current": ["team_id", "person_id"], "replacements": ["team_id", "out_person_id", "in_person_id"],
        "history_pairs": ["game_id", "team_id", "person_id_a", "person_id_b"]}


def start_probabilities(chart: Chart, r: Row, available: np.ndarray, opponent_build=None, pair=None, five=None) -> np.ndarray:
    """(m,) chance that each member starts when exactly ``available`` can play; nan without five of them. ``pair``, ``five``: the
    row's ``pair_inputs`` and ``five_context``, when the caller has them already (they do not depend on who is available)."""
    if available.sum() < 5:
        return np.full(len(available), np.nan)
    if pair is None and chart.pair_history:
        pair = pair_inputs(r.feats, r.roles, r.pairs, chart.constants)
    if five is None and len(chart.five):
        five = five_context(r.feats, r.roles, r.past)
    lp, Z = chart.log_probs(chart.scores(r.feats, r.roles, r.pairs, available, opponent_build, r.members, r.past), r.roles, available, pair, five)
    return np.exp(lp) @ Z


def _player_columns(chart: Chart, r: Row) -> dict:
    p = r.roles[:, :5].argmax(1)
    return {**{f: r.feats[:, k] for k, f in enumerate(chart.features)}, "position": [POSITIONS[k] for k in p], "height_in": r.roles[:, 5] * HEIGHT_IN[1] + HEIGHT_IN[0],
            "priority": priority_inputs(r.feats)[:, :len(chart.priority)] @ chart.priority}


def history_table(chart: Chart, rows: list[Row]) -> pd.DataFrame:
    builds = {(r.game_id, r.team_id): projected_build(r.feats, r.roles, r.available) for r in rows if r.available.any()}; out = []
    for r in rows:
        v = vacancy_inputs(r.feats, r.roles, r.pairs, r.available, r.members, r.past, chart.constants); known = r.started is not None
        out.append(pd.DataFrame(dict(game_id=r.game_id, team_id=r.team_id, person_id=r.members, game_date=r.date, season=r.season, opponent_team_id=r.opponent,
                                     available=r.available, started=pd.array(r.started if known else [None] * len(r.members), dtype="boolean"), **_player_columns(chart, r),
                                     **{n: v[:, k] for k, n in enumerate(VACANCY[:len(chart.vacancy)])},
                                     p_start=start_probabilities(chart, r, r.available, builds.get((r.game_id, r.opponent))))))
    return pd.concat(out, ignore_index=True)


def pairs_table(rows: list[Row], const: dict = CONSTANTS) -> pd.DataFrame:
    """The chart's inputs for every pair of a team-game's available players, as they stood before the game; person_id_a is the
    smaller id of the two. ``const``: the chart's numbers (``Chart.constants``)."""
    cols: dict[str, list] = {k: [] for k in ("game_id", "team_id", "person_id_a", "person_id_b", "season", "x")}
    for r in rows:
        a = np.flatnonzero(r.available); i, j = np.triu_indices(len(a), 1)
        if not len(i):
            continue
        ids = np.sort(np.stack([r.members[a[i]], r.members[a[j]]]), axis=0)
        cols["game_id"].append(np.full(len(i), r.game_id, dtype=object)); cols["team_id"].append(np.full(len(i), r.team_id, dtype=np.int64))
        cols["person_id_a"].append(ids[0]); cols["person_id_b"].append(ids[1]); cols["season"].append(np.full(len(i), r.season, dtype=np.int64))
        cols["x"].append(pair_inputs(r.feats, r.roles, r.pairs, const)[a[i], a[j]])
    x = np.concatenate(cols.pop("x")) if cols["x"] else np.zeros((0, len(PAIR_HISTORY)))
    out = pd.DataFrame({k: np.concatenate(v) if v else [] for k, v in cols.items()}).astype({"team_id": "int64", "person_id_a": "int64", "person_id_b": "int64", "season": "int64"})
    return out.assign(**{n: x[:, k] for k, n in enumerate(PAIR_HISTORY)})


def next_rows(history: History, rows: list[Row]) -> list[Row]:
    """What is known before every team's next game, over the list of its last one (teams of the latest season)."""
    last = {r.team_id: r for r in rows}; season = max(r.season for r in rows); out = []
    for t, r in sorted(last.items()):
        if r.season == season:
            F, R, P = history.before(t, season, r.members); out.append(Row(r.game_id, t, 0, season, r.date, r.members, r.available, F, R, P, past=history.past(t, season, r.members)))
    return out


def current_tables(chart: Chart, rows: list[Row]) -> tuple[pd.DataFrame, pd.DataFrame]:
    cur, rep = [], []
    for r in rows:
        everyone = np.ones(len(r.members), bool); two = pair_inputs(r.feats, r.roles, r.pairs, chart.constants) if chart.pair_history else None
        five = five_context(r.feats, r.roles, r.past) if len(chart.five) else None; p = start_probabilities(chart, r, r.available, pair=two, five=five)
        cur.append(pd.DataFrame(dict(team_id=r.team_id, person_id=r.members, last_game_id=r.game_id, last_game_date=r.date, season=r.season, available_last_game=r.available,
                                     **_player_columns(chart, r), p_start=p, p_start_all_available=start_probabilities(chart, r, everyone, pair=two, five=five))))
        m = len(r.members); i, j = (x.ravel() for x in np.meshgrid(range(m), range(m), indexing="ij")); k = i != j; i, j = i[k], j[k]
        without = np.full((m, m), np.nan)
        for a in np.flatnonzero(r.available):                                                      # the chart again with one more player missing
            left = r.available.copy(); left[a] = False; without[a] = start_probabilities(chart, r, left, pair=two, five=five)
        rt = rates(r.pairs, r.roles, chart.constants)
        if chart.pair_history:
            rt.update(pair_rates(r.pairs, r.roles, chart.constants))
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

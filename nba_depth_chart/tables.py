"""The results as tables, all of them from one pass through the games.

history        one row per game, team and listed player: what was known before the game and the chart's forecast of the starters
history_pairs  one row per game, team and pair of its available players: the chart's inputs for the pair, before the game
current        one row per team and player on the list of the team's last game: the same, before the team's next game
replacements   one row per team and ordered pair (who is out, who comes in), before the team's next game
entries        one row per team and ordered pair (who goes out, who comes in), before the team's next game: the entry law's inputs
               and the chance that one comes in when the other leaves the court (``entry.py``); written only with an entry law
entries_unlisted
               one row per ordered pair of position steps: the same for a pair with no history together, such as a player who is not
               on his team's list (``unlisted_table``); written only with the every-change law
history_replacements, history_own
               one row per game, team and ordered pair of its available players, and per available player: the entry law's scores
               before every game, for a reader who replays who comes in during the game (``in_game_tables``); only with an entry law
state_history_current, state_history_replacements
               ``current`` and ``replacements`` as they stood before every past team-game (``state_walk``, ``state_tables``), for a
               reader who replays past games from another available set than the one that played; written by scripts/state_history.py
state_history_entries, state_history_unlisted
               ``entries`` (its scores, ``STATE_ENTRIES``) and ``entries_unlisted`` likewise (``state_entries``); only with the every-change
               law in service
history_window, current_window, state_history_window
               one row per player of ``history``, ``current`` and ``state_history_current``: his window, the team's last ten games as
               the chart's network reads them (``window_table``); written only for a chart whose network reads the window

In ``current`` and ``replacements`` the available players are those of the team's last game. The opponent is not known, so its
terms are left out. A player who has changed teams since is on the old team's list until they are listed by the new one.

The tables carry the inputs of the chart they are written with: its features and vacancy inputs. A chart fitted before an input
existed has no column for it, and one fitted before the pair's own history none of ``history_pairs``: its tables are the ones it
wrote then. The rows must come from a walk with the chart's own rule of who was available and its own numbers
(``build.Inputs.walk``).

The terms of the whole five need no column of their own: a reader has them from ``position``, ``height_in`` and ``prev_started``,
and from which fives started the season's earlier games (``started`` in the earlier rows of ``history``)."""
from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pandas as pd

from nba_depth_chart import entry as E
from nba_depth_chart.chart import Chart, five_context, projected_build
from nba_depth_chart.games import HEIGHT_IN, POSITIONS
from nba_depth_chart.history import FEATURES, PAIR_STATS, WINDOW, WINDOW_ENTRIES, History, Row, walk
from nba_depth_chart.history import window as player_windows
from nba_depth_chart.replacement import CONSTANTS, PAIR_HISTORY, VACANCY, _apart_edge, pair_inputs, pair_rates, rates, vacancy_inputs

KEYS = {"history": ["game_id", "team_id", "person_id"], "current": ["team_id", "person_id"], "replacements": ["team_id", "out_person_id", "in_person_id"],
        "history_pairs": ["game_id", "team_id", "person_id_a", "person_id_b"], "entries": ["team_id", "out_person_id", "in_person_id"],
        "history_replacements": ["game_id", "team_id", "out_person_id", "in_person_id"], "history_own": ["game_id", "team_id", "person_id"],
        "entries_unlisted": ["out_step", "in_step"],
        "state_history_current": ["game_id", "team_id", "person_id"], "state_history_replacements": ["game_id", "team_id", "out_person_id", "in_person_id"],
        "state_history_entries": ["game_id", "team_id", "out_person_id", "in_person_id"], "state_history_unlisted": ["game_date", "out_step", "in_step"],
        "history_window": ["game_id", "team_id", "person_id"], "current_window": ["team_id", "person_id"], "state_history_window": ["game_id", "team_id", "person_id"]}
IN_GAME = ["fill", "plays_more", "apart", "depth_edge_directed", "fills", "openings"]       # float32 in history_replacements


def change_columns(change=None) -> tuple[list[str], list[str]]:
    """The every-change law's columns: (those of a pair of players, in history_replacements and entries; those of a player, in
    history_own), in order. A law with networks (``change_net``) adds, in history_replacements and history_own, the entry law's
    inputs themselves (``RAW``), which the networks read; entries and entries_unlisted carry them already."""
    from nba_depth_chart.change import BLOCKS, PAIR_BLOCKS
    net = change is not None and change.net is not None
    return ([n for b in BLOCKS for n in (f"leave_score_{b}", f"stay_score_{b}")] + [f"together_score_{b}" for b in PAIR_BLOCKS] + (RAW[0] if net else []),
            [f"own_score_{b}" for b in BLOCKS] + ["minutes_short", "minutes_long_48"] + (RAW[1] if net else []))


RAW = ([f"x_{n}" for n in E.LEAVE + E.STAY], [f"x_{n}" for n in E.OWN])   # the entry law's inputs in history_replacements (leave of out to in, stay), history_own


def _change_scores(change, leave: np.ndarray | None, stay: np.ndarray | None, own: np.ndarray | None) -> dict:
    """The every-change law's scores by block for pairs with the entry law's inputs ``leave`` (n, LEAVE) and ``stay`` (n, STAY), and
    for players with ``own`` (m, OWN): each block of ``Change.blocks`` alone. A reader sums the blocks that hold at a change."""
    from nba_depth_chart.change import BLOCKS, PAIR_BLOCKS
    W, V = change.blocks(); L, S = len(E.LEAVE), len(E.LEAVE) + len(E.STAY); out = {}
    if leave is not None:
        lv, st, tg = leave @ W[:, :L].T, stay @ W[:, L:S].T, stay @ V.T
        for q, b in enumerate(BLOCKS):
            out[f"leave_score_{b}"], out[f"stay_score_{b}"] = lv[:, q], st[:, q]
        out |= {f"together_score_{b}": tg[:, q] for q, b in enumerate(PAIR_BLOCKS)}
    if own is not None:
        ow = own @ W[:, S:].T; out |= {f"own_score_{b}": ow[:, q] for q, b in enumerate(BLOCKS)}
    return out


def start_probabilities(chart: Chart, r: Row, available: np.ndarray, opponent_build=None, pair=None, five=None) -> np.ndarray:
    """(m,) chance that each member starts when exactly ``available`` can play; nan without five of them. ``pair``, ``five``: the
    row's ``pair_inputs`` and ``five_context``, when the caller has them already (they do not depend on who is available)."""
    if available.sum() < 5:
        return np.full(len(available), np.nan)
    if pair is None and chart.pair_history:
        pair = pair_inputs(r.feats, r.roles, r.pairs, chart.constants)
    if five is None and len(chart.five):
        five = five_context(r.feats, r.roles, r.past)
    v = vacancy_inputs(r.feats, r.roles, r.pairs, available, r.members, r.past, chart.constants)
    lp, Z = chart.log_probs(chart.scores(r.feats, r.roles, r.pairs, available, opponent_build, r.members, r.past, v), r.roles, available, pair, five,
                            chart.net_inputs(r.feats, r.roles, v), player_windows(r) if chart.window else None)
    return np.exp(lp) @ Z


def _player_columns(chart: Chart, r: Row) -> dict:
    p = r.roles[:, :5].argmax(1)
    return {**{f: r.feats[:, k] for k, f in enumerate(chart.features)}, "position": [POSITIONS[k] for k in p], "height_in": r.roles[:, 5] * HEIGHT_IN[1] + HEIGHT_IN[0],
            "priority": chart.priority_scores(r.feats)}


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


def next_rows(history: History, rows: list[Row], as_of=None) -> list[Row]:
    """What is known before every team's next game, over the list of its last one (teams of the latest season). ``as_of``: the date
    the windows' days are counted to (``history.window``), the day the tables are made for; by default the day after the last game
    of ``rows``. The next game's own date is not known here: a reader who knows it counts the days again from the games' dates
    (``window_table``)."""
    last = {r.team_id: r for r in rows}; season = max(r.season for r in rows); out = []
    as_of = max(r.date for r in rows) + pd.Timedelta(days=1) if as_of is None else pd.Timestamp(as_of)
    for t, r in sorted(last.items()):
        if r.season == season:
            F, R, P = history.before(t, season, r.members)
            out.append(Row(r.game_id, t, 0, season, r.date, r.members, r.available, F, R, P, past=history.past(t, season, r.members), recent=history.recent(t, season), as_of=as_of))
    return out


def window_table(rows: list[Row], key: str = "history") -> pd.DataFrame:
    """Each listed player's window as the chart's network reads it (``history.window``), for a reader who works the chances out again.

    ``key``: "history" for the rows of the walk (game_id, team_id, person_id), "current" for those of ``next_rows`` (team_id,
    person_id). Then, for k = 1 (the oldest) to ``history.WINDOW`` (the team's last game):

    as_of_date       the date the days are counted to: the game's own in history, the day the tables were made for in current
                     (the dates are datetime64[us], as ``history``'s game_date)
    game_date_k      the date of the team's k-th game of the window; empty where the season has too few earlier games
    on_list_k .. missing_k
                     the six entries of ``history.WINDOW_ENTRIES`` for that game, as ``history.window`` defines them

    The network reads the entries game by game, the oldest first: on_list_1 .. missing_1, on_list_2 .. For another date D than
    as_of_date, days_k = log(1 + days from game_date_k to D) / log(``history.WINDOW_DAYS``), and zero where missing_k is 1; no other
    entry depends on the date."""
    ids, blocks, dates, cols = [], [], [], {n: [] for n in (["game_id"] if key == "history" else []) + ["team_id", "as_of_date"]}
    for r in rows:
        m = len(r.members); ids.append(r.members.astype(np.int64)); blocks.append(player_windows(r).reshape(m, -1))
        d = np.full(WINDOW, np.datetime64("NaT"), dtype="datetime64[us]"); d[WINDOW - len(r.recent):] = [np.datetime64(pd.Timestamp(x[0]), "us") for x in r.recent]
        dates.append(np.broadcast_to(d, (m, WINDOW)))
        if key == "history":
            cols["game_id"].append(np.full(m, r.game_id, dtype=object))
        cols["team_id"].append(np.full(m, r.team_id, dtype=np.int64))
        cols["as_of_date"].append(np.full(m, np.datetime64(pd.Timestamp(r.date if r.as_of is None else r.as_of), "us"), dtype="datetime64[us]"))
    X = np.concatenate(blocks) if blocks else np.zeros((0, WINDOW * len(WINDOW_ENTRIES))); D = np.concatenate(dates) if dates else np.zeros((0, WINDOW), dtype="datetime64[us]")
    out = {n: np.concatenate(v) if v else [] for n, v in cols.items()}; out["person_id"] = np.concatenate(ids) if ids else []
    order = [*(["game_id"] if key == "history" else []), "team_id", "person_id", "as_of_date"]; out = {n: out[n] for n in order}
    for k in range(WINDOW):
        out[f"game_date_{k + 1}"] = D[:, k]
        for q, n in enumerate(WINDOW_ENTRIES):
            out[f"{n}_{k + 1}"] = X[:, k * len(WINDOW_ENTRIES) + q]
    return pd.DataFrame(out).astype({"team_id": "int64", "person_id": "int64"})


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


def state_walk(games, history: History, seasons) -> Iterator[tuple[Row | None, Row]]:
    """(state, row) for every team-game of the walk (``history.walk``), in its order; ``row`` is the walk's row of the game.

    ``state`` is what ``current`` and ``replacements`` would hold on the morning of the game over the game's own list: the team's
    history after its last game (its game_id and date), the available players those of that game, as in ``next_rows``; its windows'
    days are counted to the game's date. The list is
    the game's, known before it (who is listed says nothing of who plays), so that a player who joined the team since has his own
    rows and one who left has none; where the list is the last game's, the state is exactly what was published that morning.
    ``None`` for a season not in ``seasons``, and for a team's first game of a season, which has no state of its own season."""
    last: dict[int, Row] = {}
    for r in walk(games, history):
        p = last.get(r.team_id); s = None
        if r.season in seasons and p is not None and p.season == r.season:
            s = Row(p.game_id, r.team_id, 0, r.season, p.date, r.members, np.isin(r.members, p.members[p.available]), r.feats, r.roles, r.pairs, past=r.past,
                    recent=r.recent, as_of=r.date)
        last[r.team_id] = r
        yield s, r


def state_cut(state: Row, r: Row) -> Row:
    """The state before ``r``'s game with that game's available players: the walk's row of the game, without its result.
    ``history_table`` of it is the game's ``history`` rows."""
    return Row(r.game_id, r.team_id, r.opponent, r.season, r.date, state.members, r.available, state.feats, state.roles, state.pairs, r.started, state.past, state.recent)


def state_tables(chart: Chart, pairs: list[tuple[Row, Row]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(state_history_current, state_history_replacements) of (state, row) pairs of ``state_walk``: ``current_tables`` of each state,
    keyed by the game it precedes (game_id, game_date)."""
    cur, rep = [], []
    for s, r in pairs:
        c, x = current_tables(chart, [s]); cur.append(c.assign(game_id=r.game_id, game_date=r.date)); rep.append(x.assign(game_id=r.game_id, game_date=r.date))
    return pd.concat(cur, ignore_index=True), pd.concat(rep, ignore_index=True)


STATE_ENTRIES = ["team_id", "out_person_id", "in_person_id", "last_game_id", "last_game_date", "season", "out_starts", "in_starts", "leave_score", "stay_score",
                 "own_score", "minutes_long_48"]         # the columns of ``entries`` a state keeps, before the every-change law's


def state_entries(entry: E.Entry, chart: Chart, pairs: list[tuple[Row, Row]], change) -> pd.DataFrame:
    """state_history_entries of (state, row) pairs of ``state_walk``: ``entries_table`` of each state, keyed by the game it precedes
    (game_id, game_date), with the columns ``STATE_ENTRIES`` and the every-change law's (no entry law inputs, no p_enter)."""
    pc, oc = change_columns(); cols = STATE_ENTRIES + pc + [c for c in oc if c != "minutes_long_48"]
    cols += [n for n in E.NAMES if n not in cols] if change.net is not None else []; out = []
    for s, r in pairs:
        out.append(entries_table(entry, chart, [s], change)[cols].assign(game_id=r.game_id, game_date=r.date))
    return pd.concat(out, ignore_index=True)


def entries_table(entry: E.Entry, chart: Chart, rows: list[Row], change=None) -> pd.DataFrame:
    """For every team's next game (``next_rows``) and ordered pair of its list (out, in):

    fill .. edge              the entry law's inputs for ``in`` coming in when ``out`` leaves (``entry.LEAVE``)
    lift .. guards            for ``in`` coming in while ``out`` stays on court; the same both ways (``entry.STAY``)
    minutes_long_48 .. minutes_short_48
                              ``in``'s own (``entry.OWN``)
    leave_score, stay_score, own_score
                              the three parts, weighted: with the five on court C and the players Out leaving it,
                              s_in = sum over Out of leave_score(out, in) + sum over C - Out of stay_score(c, in) + own_score(in), and
                              P(In = I) = exp(sum over I of s) / the same summed over every set of |Out| players of the bench
    out_starts, in_starts     in the most likely starting five of the chart with the last game's available players
    p_enter                   the chance ``in`` comes in when ``out`` leaves alone, that five on court, from the last game's available
                              players who are not in it; empty unless out starts, in does not and in was available

    With the every-change law in service (``change``, ``change.py``), also its scores by block, as in ``in_game_tables``:
    leave_score_<b>, stay_score_<b>, together_score_<b> of the pair, own_score_<b> of ``in``, and ``in``'s minutes_short (minutes a
    game). The inputs are counted with the entry law's numbers, which must be the chart's (``scripts/promote.py`` sees to it)."""
    out, w, L, S = [], entry.weights, len(E.LEAVE), len(E.LEAVE) + len(E.STAY)
    for r in rows:
        m = len(r.members); top = np.zeros(m, bool); p = np.full((m, m), np.nan)
        if r.available.sum() >= 5:
            two = pair_inputs(r.feats, r.roles, r.pairs, chart.constants) if chart.pair_history else None
            five = five_context(r.feats, r.roles, r.past) if len(chart.five) else None
            v = vacancy_inputs(r.feats, r.roles, r.pairs, r.available, r.members, r.past, chart.constants)
            lp, Z = chart.log_probs(chart.scores(r.feats, r.roles, r.pairs, r.available, None, r.members, r.past, v), r.roles, r.available, two, five,
                                    chart.net_inputs(r.feats, r.roles, v), player_windows(r) if chart.window else None)
            top = Z[int(np.argmax(lp))].astype(bool)
        c = E.counted(r.feats, r.roles, r.pairs, entry.constants); bench = np.flatnonzero(r.available & ~top)
        for a in np.flatnonzero(top) if len(bench) else []:
            p[a, bench] = entry.chances(c, [a], np.flatnonzero(top & (np.arange(m) != a)), bench)
        i, j = (x.ravel() for x in np.meshgrid(range(m), range(m), indexing="ij")); k = i != j; i, j = i[k], j[k]
        x = np.concatenate([c.leave[i, j], c.stay[j, i], c.own[j]], axis=1)
        more = {} if change is None else {**_change_scores(change, x[:, :L], x[:, L:S], x[:, S:]), "minutes_short": r.feats[j, FEATURES.index("minutes_short")]}
        out.append(pd.DataFrame(dict(team_id=r.team_id, out_person_id=r.members[i], in_person_id=r.members[j], last_game_id=r.game_id, last_game_date=r.date, season=r.season,
                                     out_starts=top[i], in_starts=top[j], **{n: x[:, q] for q, n in enumerate(E.NAMES)}, leave_score=x[:, :L] @ w[:L],
                                     stay_score=x[:, L:S] @ w[L:S], own_score=x[:, S:] @ w[S:], p_enter=p[i, j], **more)))
    return pd.concat(out, ignore_index=True)


def unlisted_table(entry: E.Entry, change, history: History) -> pd.DataFrame:
    """For a pair of players with no history together, as a player who is not on his team's list has with all of it: one row per
    ordered pair of position steps (out_step of who goes out or stays, in_step of who comes in; 0 guard .. 4 center, ``games.POSITION_INDEX``).

    fill .. guards            the entry law's leave and stay inputs of the pair: with no history they depend on the two steps alone
                              (not on height)
    minutes_long_48 .. minutes_short_48, minutes_short
                              own inputs of a player with no record in the league: the league's running means as of the last game
                              (``History.before``), the same on every row. A player with a record has his own in ``entries``, as
                              ``in`` on his last team's list
    leave_score, stay_score, own_score, and the every-change law's scores by block, as in ``entries_table``."""
    from nba_depth_chart.history import PRIOR
    prior = history.league / history.league_n if history.league_n else PRIOR; out = []
    p = np.clip(prior[2], 0.01, 0.99); own = np.array([prior[0] / 48, np.log(p / (1 - p)), prior[1], prior[0] / 48])
    w, L, S = entry.weights, len(E.LEAVE), len(E.LEAVE) + len(E.STAY)
    for a in range(len(POSITIONS)):
        for b in range(len(POSITIONS)):
            roles = np.zeros((2, len(POSITIONS) + 1)); roles[0, a] = roles[1, b] = 1.0
            c = E.counted(np.zeros((2, len(FEATURES))), roles, np.zeros((2, 2, len(PAIR_STATS))), entry.constants)
            x = np.concatenate([c.leave[0, 1], c.stay[1, 0], own])[None]
            out.append(pd.DataFrame(dict(out_step=a, in_step=b, **{n: x[:, q] for q, n in enumerate(E.NAMES)}, minutes_short=prior[0], leave_score=x[:, :L] @ w[:L],
                                         stay_score=x[:, L:S] @ w[L:S], own_score=x[:, S:] @ w[S:], **_change_scores(change, x[:, :L], x[:, L:S], x[:, S:]))))
    return pd.concat(out, ignore_index=True)


def in_game_tables(entry: E.Entry, rows: list[Row], change=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The entry law's scores for every team-game of the walk, as they stood before the game: (history_replacements, history_own).

    history_replacements      one row per game, team and ordered pair (out, in) of its available players:
        fill                  chance that in takes out's place when out goes out and in is on the bench (``replacement.rates``)
        plays_more            chance that out plays longer than in
        apart                 share of in's time spent without out, 1 - together / (seconds + apart_seconds)
        depth_edge_directed   apart * fill * plays_more, from out to in only
        fills, openings       the pair's counts behind fill, faded (``history.PAIR_FADE``): in came in for out; out went out
        leave_score           the entry law's part of in's score when out leaves the court: w . (log fill, near, apart,
                              log plays_more, edge)
        stay_score            its part when out stays on court while in comes in: w . (lift, conflict, bigs, guards); the same
                              both ways
    history_own               one row per game, team and available player:
        own_score             w . (minutes_long_48, start_long_logit, played_long, minutes_short_48)

    With the every-change law in service (``change``, ``change.py``), also its scores by block b of ``change.BLOCKS`` (shared, first,
    ps, bench, both, starter): leave_score_<b>, stay_score_<b> and own_score_<b>, the same three parts weighted by block b alone
    (``Change.blocks``); together_score_<b> for b of ``change.PAIR_BLOCKS``, the pair term of two bench players coming in together,
    their stay inputs weighted by block b of the pairs' weights; and, in history_own, minutes_short (minutes a game) and
    minutes_long_48, as known before the game. At a change, s_j's part from these inputs is the sum over the blocks that hold (shared,
    the change's regimes, and starter when j started the game) of leave_score over who left, stay_score over who stayed on court and
    own_score; a set I adds together_score over its pairs, summed over shared and the change's regimes. The rest of s_j is counted in
    the game (``change.py``).

    With a law with networks (``change_net``), also the entry law's inputs themselves, which the networks read: x_fill .. x_edge
    (``entry.LEAVE``, of in when out leaves) and x_lift .. x_guards (``entry.STAY``, the same both ways) in history_replacements,
    x_minutes_long_48 .. x_minutes_short_48 (``entry.OWN``) in history_own.

    With the five on court C and the players Out leaving it, s_in = sum over Out of leave_score(out, in) + sum over C - Out of
    stay_score(c, in) + own_score(in), and P(In = I) = exp(sum over I of s) / the same summed over every set of |Out| players of the
    bench, as in ``entries_table``. The first six columns are float32, the scores float64. Counted with the entry law's numbers,
    which must be the chart's, on the rows of the chart's walk."""
    w, L, S, const = entry.weights, len(E.LEAVE), len(E.LEAVE) + len(E.STAY), entry.constants; fills, openings = PAIR_STATS.index("fills"), PAIR_STATS.index("openings")
    pair_cols, own_cols = change_columns(change) if change is not None else ([], [])
    net = change is not None and change.net is not None
    rep: dict[str, list] = {k: [] for k in ["game_id", "team_id", "out_person_id", "in_person_id", "season", *IN_GAME, "leave_score", "stay_score", *pair_cols]}
    own: dict[str, list] = {k: [] for k in ["game_id", "team_id", "person_id", "season", "own_score", *own_cols]}
    for r in rows:
        a = np.flatnonzero(r.available)
        if not len(a):
            continue
        c = E.counted(r.feats, r.roles, r.pairs, const)
        for k, v in (("game_id", np.full(len(a), r.game_id, dtype=object)), ("team_id", np.full(len(a), r.team_id, dtype=np.int64)),
                     ("person_id", r.members[a].astype(np.int64)), ("season", np.full(len(a), r.season, dtype=np.int64)), ("own_score", c.own[a] @ w[S:])):
            own[k].append(v)
        if change is not None:
            for k, v in _change_scores(change, None, None, c.own[a]).items():
                own[k].append(v)
            own["minutes_short"].append(r.feats[a, FEATURES.index("minutes_short")])
            own["minutes_long_48"].append(r.feats[a, FEATURES.index("minutes_long")] / 48)
            for q, n in enumerate(RAW[1] if net else []):
                own[n].append(c.own[a, q])
        if len(a) < 2:
            continue
        i, j = (x.ravel() for x in np.meshgrid(a, a, indexing="ij")); k = i != j; i, j = i[k], j[k]; n = len(i)
        rt = rates(r.pairs, r.roles, const); apart, edge = _apart_edge(r.pairs, rt, const)
        for name, v in (("game_id", np.full(n, r.game_id, dtype=object)), ("team_id", np.full(n, r.team_id, dtype=np.int64)),
                        ("out_person_id", r.members[i].astype(np.int64)), ("in_person_id", r.members[j].astype(np.int64)), ("season", np.full(n, r.season, dtype=np.int64)),
                        ("fill", rt["fill"][i, j]), ("plays_more", rt["plays_more"][i, j]), ("apart", apart[i, j]), ("depth_edge_directed", edge[i, j]),
                        ("fills", r.pairs[i, j, fills]), ("openings", r.pairs[i, j, openings]), ("leave_score", c.leave[i, j] @ w[:L]), ("stay_score", c.stay[j, i] @ w[L:S])):
            rep[name].append(np.asarray(v, dtype=np.float32) if name in IN_GAME else v)
        if change is not None:
            for k, v in _change_scores(change, c.leave[i, j], c.stay[j, i], None).items():
                rep[k].append(v)
            for q, n in enumerate(RAW[0] if net else []):
                rep[n].append(c.leave[i, j, q] if q < len(E.LEAVE) else c.stay[j, i, q - len(E.LEAVE)])
    frame = lambda d: pd.DataFrame({k: np.concatenate(v) if v else [] for k, v in d.items()})                               # noqa: E731
    types = {"team_id": "int64", "season": "int64"}
    return (frame(rep).astype({**types, "out_person_id": "int64", "in_person_id": "int64", **dict.fromkeys(IN_GAME, "float32"), "leave_score": "float64", "stay_score": "float64",
                               **dict.fromkeys(pair_cols, "float64")}),
            frame(own).astype({**types, "person_id": "int64", "own_score": "float64", **dict.fromkeys(own_cols, "float64")}))


def check(tables: dict[str, pd.DataFrame]) -> None:
    """Keys are unique, the chances of a team's available players add up to five, those of who comes in for a starter to one, and
    the entry law's scores are numbers."""
    for name, d in tables.items():
        if d.duplicated(KEYS[name]).any():
            raise ValueError(f"{name}: repeated keys")
    for name, like in (("history_window", "history"), ("current_window", "current"), ("state_history_window", "state_history_current")):
        if name in tables and (like not in tables or not tables[name][KEYS[name]].reset_index(drop=True).equals(tables[like][KEYS[name]].reset_index(drop=True))):
            raise ValueError(f"{name}: its rows are not those of {like}")
    for name, by in (("history", ["game_id", "team_id"]), ("current", ["team_id"]), ("state_history_current", ["game_id", "team_id"])):
        if name not in tables:
            continue
        s = tables[name].groupby(by).p_start.agg(lambda x: x.sum(min_count=1)).dropna()
        if (s - 5).abs().max() > 1e-6:
            raise ValueError(f"{name}: chances to start do not add up to five")
    if "entries" in tables:
        s = tables["entries"].groupby(["team_id", "out_person_id"]).p_enter.agg(lambda x: x.sum(min_count=1)).dropna()
        if (s - 1).abs().max() > 1e-6:
            raise ValueError("entries: the chances of who comes in do not add up to one")
    for name, cols in (("history_replacements", ["leave_score", "stay_score"]), ("history_own", ["own_score"])):
        cols = cols + [c for c in tables.get(name, pd.DataFrame()).columns if c.rsplit("_", 1)[0] in ("leave_score", "stay_score", "together_score", "own_score")]
        if name in tables and not np.isfinite(tables[name][cols].to_numpy()).all():
            raise ValueError(f"{name}: a score that is not a number")

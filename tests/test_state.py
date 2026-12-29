"""The state before every past team-game (tables.state_walk, state_cut, state_tables)."""
import numpy as np
import pandas as pd
from test_chart import listings, season, some_chart

from nba_depth_chart.history import History, walk
from nba_depth_chart.tables import check, current_tables, history_table, next_rows, state_cut, state_tables, state_walk


def traded(games):
    """The made-up season with player 109 off team 1's list from its sixth game and 305, never seen, on it then: lists that change."""
    out = []
    for g in games:
        if g.team_id == 1 and g.game_id >= "0022400005":
            g.members = np.where(g.members == 109, 305, g.members)
        out.append(g)
    return out


def pairs_and_rows(chart_numbers=None):
    h = History(listings((1, 2, 3)), chart_numbers); got = list(state_walk(traded(season(np.random.default_rng(0))), h, {2025}))
    return [(s, r) for s, r in got if s is not None], [r for _, r in got]


def test_the_walk_is_the_walk():
    _, rows = pairs_and_rows(); plain = list(walk(traded(season(np.random.default_rng(0))), History(listings((1, 2, 3)))))
    assert [(r.game_id, r.team_id) for r in rows] == [(r.game_id, r.team_id) for r in plain]
    for a, b in zip(rows, plain):
        np.testing.assert_array_equal(a.feats, b.feats); np.testing.assert_array_equal(a.pairs, b.pairs)


def test_cut_to_the_games_available_gives_its_history_rows():
    pairs, _ = pairs_and_rows(); c = some_chart(np.random.default_rng(3))
    assert len(pairs) == 14                                                    # every game but each team's first
    a, b = history_table(c, [state_cut(s, r) for s, r in pairs]), history_table(c, [r for _, r in pairs])
    pd.testing.assert_frame_equal(a, b, check_exact=True)


def test_the_state_is_what_the_morning_would_have_published():
    """Exactly, where the game's list is the last game's; where it changed, the players on both have the same inputs."""
    pairs, _ = pairs_and_rows(); c = some_chart(np.random.default_rng(4)); cur, rep = state_tables(c, pairs)
    check({"state_history_current": cur, "state_history_replacements": rep})
    games = traded(season(np.random.default_rng(0))); changed = 0
    for day in sorted({g.date for g in games})[1:]:
        h = History(listings((1, 2, 3))); rows = list(walk([g for g in traded(season(np.random.default_rng(0))) if g.date < day], h))
        c2, r2 = current_tables(c, next_rows(h, rows)); ids = {g.game_id for g in games if g.date == day}
        for team in (1, 2):
            mine, theirs = cur[cur.game_id.isin(ids) & (cur.team_id == team)], c2[c2.team_id == team]
            same = set(mine.person_id) == set(theirs.person_id); changed += not same
            cols = [x for x in theirs.columns if x not in ("team_id", "person_id") and pd.api.types.is_numeric_dtype(theirs[x])]
            cols = cols if same else [x for x in cols if x in c.features]
            m = mine.merge(theirs, on=["team_id", "person_id"], suffixes=("", "_m")); assert len(m) == len(theirs) - (not same)
            for k in cols:
                np.testing.assert_allclose(m[k].astype(float), m[k + "_m"].astype(float), rtol=0, atol=1e-12, err_msg=f"{day:%Y-%m-%d} {team} {k}")
            if same:
                mr, tr = rep[rep.game_id.isin(ids) & (rep.team_id == team)], r2[r2.team_id == team]
                x = mr.merge(tr, on=["team_id", "out_person_id", "in_person_id"], suffixes=("", "_m")); assert len(x) == len(tr) == len(mr)
                for k in [x_ for x_ in tr.columns if x_ not in ("team_id", "out_person_id", "in_person_id") and pd.api.types.is_numeric_dtype(tr[x_])]:
                    np.testing.assert_allclose(x[k].astype(float), x[k + "_m"].astype(float), rtol=0, atol=1e-12, err_msg=f"{day:%Y-%m-%d} {team} {k}")
    assert changed == 1                                                        # team 1's sixth game, with 305 for 109


def test_the_state_is_over_the_games_list():
    pairs, _ = pairs_and_rows(); cur, _ = state_tables(some_chart(np.random.default_rng(5)), pairs)
    for s, r in pairs:
        t = cur[(cur.game_id == r.game_id) & (cur.team_id == r.team_id)]
        assert t.person_id.tolist() == r.members.tolist() and (t.last_game_id != r.game_id).all()
    t = cur[cur.person_id == 305]; assert len(t) and not t.available_last_game.iloc[0]   # new to the list: not available for the last game


def test_the_every_change_scores_of_the_state():
    """The state's entries: for the game's available players, the game's own in-game tables exactly; on a morning whose list is the
    last game's, what the update would have published; a player new to the list (305) has his rows; the unlisted table of a date is
    the walk's of the games before it."""
    from nba_depth_chart import change as K, entry as E
    from nba_depth_chart.replacement import CONSTANTS
    from nba_depth_chart.tables import change_columns, entries_table, in_game_tables, state_entries, unlisted_table
    pairs, _ = pairs_and_rows(); rng = np.random.default_rng(5); c = some_chart(rng)
    law, entry = K.Change(rng.normal(size=len(K.NAMES)), dict(CONSTANTS)), E.Entry(rng.normal(size=len(E.NAMES)), dict(CONSTANTS))
    ent = state_entries(entry, c, pairs, law); check({"state_history_entries": ent}); pc, oc = change_columns()
    assert 305 in set(ent.in_person_id) and "p_enter" not in ent and not set(E.NAMES[:-4]) & set(ent.columns)
    rep, own = in_game_tables(entry, [r for _, r in pairs], law); keys = ["game_id", "team_id", "out_person_id", "in_person_id"]
    m = ent.merge(rep, on=keys, suffixes=("", "_g")); assert len(m) == len(rep)
    for k in pc:
        np.testing.assert_allclose(m[k], m[k + "_g"], rtol=0, atol=1e-12, err_msg=k)
    o = ent.merge(own.rename(columns={"person_id": "in_person_id"}), on=["game_id", "team_id", "in_person_id"], suffixes=("", "_g"))
    for k in oc:
        np.testing.assert_allclose(o[k], o[k + "_g"], rtol=0, atol=1e-12, err_msg=k)
    games = traded(season(np.random.default_rng(0))); day = sorted({g.date for g in games})[3]; ids = {g.game_id for g in games if g.date == day}
    h = History(listings((1, 2, 3))); rows = list(walk([g for g in traded(season(np.random.default_rng(0))) if g.date < day], h))
    e2 = entries_table(entry, c, next_rows(h, rows), law); mine = ent[ent.game_id.isin(ids)]
    x = mine.merge(e2, on=["team_id", "out_person_id", "in_person_id"], suffixes=("", "_m")); assert len(x) == len(mine) == len(e2)
    for k in [k for k in mine.columns if k + "_m" in x and pd.api.types.is_numeric_dtype(mine[k])]:
        np.testing.assert_allclose(x[k].astype(float), x[k + "_m"].astype(float), rtol=0, atol=1e-12, err_msg=k)
    u = unlisted_table(entry, law, h); h2 = History(listings((1, 2, 3)))
    for s, r in state_walk(traded(season(np.random.default_rng(0))), h2, {2025}):
        if r.date == day:
            pd.testing.assert_frame_equal(unlisted_table(entry, law, h2), u, check_exact=True); break

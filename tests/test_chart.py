"""Made-up games only: no hub, no network."""
import json
from itertools import combinations

import numpy as np
import pandas as pd
import pytest

from nba_depth_chart import chart as C
from nba_depth_chart.games import T_REG, Listings, complete, court_matrix, rosters
from nba_depth_chart.history import (FEATURES, GAME_SCORE_MINUTES, GAME_SCORE_RATE, PAIR_STATS, PLUS_MINUS_MINUTES, SLOW, FAST, TAU_LONG, TAU_SHORT, Game, History,
                                     game_pairs, nearness, walk)
from nba_depth_chart.replacement import (APART_S, BACK_GAMES, CONSTANTS, CONTEXT_FADE, CONTEXT_FLOOR, CONTEXT_PRIOR, CORE, LEAGUE_FILL, PAIR_HISTORY, PRIOR_OPENINGS,
                                         VACANCY, edges, first_game_back, like_context, pair_inputs, pair_rates, rates, vacancy_inputs)
from nba_depth_chart.tables import check, current_tables, history_table, next_rows, pairs_table

F = {f: k for k, f in enumerate(FEATURES)}; P = {p: k for k, p in enumerate(PAIR_STATS)}; POS = ["G", "G", "F", "F", "C", "G", "F", "C", "G-F", "F-C"]
PLAYED = ["game_score_short", "plus_minus_long", "plus_minus_short"]           # the features of recent play
# the constants of the chart of 20 December 2026, the first to save them
CONSTANTS_20 = ["league_fill", "prior_openings", "prior_games", "positions", "near_step", "apart_seconds", "game_seconds", "core", "context_fade", "context_prior",
                "context_floor"]


def listings(teams=(1, 2)):
    ids = [100 * t + k for t in teams for k in range(10)]
    return Listings(pd.DataFrame(dict(player_id=ids, season=2024, position=POS * len(teams), height=["6-6"] * len(ids))), pd.DataFrame(columns=["player_id", "position", "height"]))


def game(n, team, opp, date, rng, out=(), start=None):
    """Ten players, five start, one random swap a minute; minutes, game score and plus-minus of the box score, at random."""
    ids = 100 * team + np.arange(10); av = ~np.isin(np.arange(10), out); on = list(start if start is not None else np.flatnonzero(av)[:5]); X = np.zeros((T_REG, 10), bool); started = np.isin(np.arange(10), on)
    for m in range(48):
        X[60 * m:60 * (m + 1), on] = True
        bench = [k for k in np.flatnonzero(av) if k not in on]; on[rng.integers(5)] = int(rng.choice(bench))
    box = np.random.default_rng(1000 * team + n).normal(size=(10, 3)) * [0, 6, 8] + np.c_[X.sum(0) / 60, 0.37 * X.sum(0) / 60, np.zeros(10)]; box[~av] = np.nan
    return Game(f"00224{n:05d}", team, opp, 2025, pd.Timestamp(date), ids, av, started, X.sum(0), True, np.packbits(X, axis=0), box)


def season(rng, n=8):
    g = []
    for k in range(n):
        out = {1: (0,) if k in (3, 4) else (), 2: (6,) if k == 5 else ()}
        g += [game(k, t, 3 - t, f"2024-11-{k + 1:02d}", rng, out[t]) for t in (1, 2)]
    return g


@pytest.fixture
def rows():
    return list(walk(season(np.random.default_rng(0)), History(listings())))


def some_chart(rng):
    return C.Chart(rng.normal(size=len(C.PRIORITY)), rng.normal(size=len(VACANCY)), rng.normal(size=3), rng.normal(size=len(C.PAIR)), np.array([.4, .3, 0.]))


def earlier(chart, path, priority=11, vacancy=5, pair=3, constants=None):
    """The chart as one fitted before later inputs would have stored it: by default the first chart of this spoke (19 December
    2026), which saved no constants."""
    chart.save(path); d = json.loads(path.read_text())
    d["constants"] = {k: d["constants"][k] for k in constants or []}
    if constants is None:
        del d["constants"]
    for part, n in (("priority", priority), ("vacancy", vacancy), ("pair", pair)):
        d[part] = dict(list(d[part].items())[:n])
    path.write_text(json.dumps(d))
    return C.Chart.load(path)


def test_no_result_reaches_its_own_rows():
    """Changing what happened on the last date changes none of that date's rows, and no earlier ones."""
    a, b = season(np.random.default_rng(0)), season(np.random.default_rng(0))
    for g in b[-2:]:
        new = game(int(g.game_id[-5:]), g.team_id, g.opponent, g.date, np.random.default_rng(99), start=[5, 6, 7, 8, 9]); g.started, g.seconds, g.packed = new.started, new.seconds, new.packed
    for x, y in zip(walk(a, History(listings())), walk(b, History(listings()))):
        np.testing.assert_array_equal(x.feats, y.feats); np.testing.assert_array_equal(x.pairs, y.pairs); np.testing.assert_array_equal(x.past, y.past)


def test_prev_started_and_absence(rows):
    r = [r for r in rows if r.team_id == 1]
    assert r[3].feats[:, F["prev_started"]].tolist() == [1] * 5 + [0] * 5 and not r[3].available[0]
    assert r[4].feats[:, F["prev_started"]].tolist() == [0, 1, 1, 1, 1, 1, 0, 0, 0, 0]                  # player 5 took the place of player 0
    assert r[5].feats[0, F["returning"]] == 1 and r[6].feats[0, F["returning"]] == 0


def test_pair_counts_against_a_plain_loop():
    g = game(1, 1, 2, "2024-11-01", np.random.default_rng(3), out=(2,)); X = g.matrix()
    X[1000:1100] = False; X[1000:1100, [5, 6, 7, 8, 9]] = True                                      # several change at once
    near = nearness(History(listings()).roles(g.members, 2025)); got = game_pairs(X, g.available, g.started, near)
    subs, fills, ch = (np.zeros((10, 10)) for _ in range(3))
    for t in range(1, T_REG):
        if t % 720 == 0 or (X[t] == X[t - 1]).all():
            continue
        out, inn = np.flatnonzero(X[t - 1] & ~X[t]), np.flatnonzero(~X[t - 1] & X[t])
        for i in out:
            for j in inn:
                subs[i, j] += 1; fills[i, j] += near[i, j] / near[out, j].sum()
            for j in np.flatnonzero(~X[t - 1] & g.available):
                ch[i, j] += 1
    np.testing.assert_allclose(got[..., P["subs"]], subs); np.testing.assert_allclose(got[..., P["fills"]], fills); np.testing.assert_allclose(got[..., P["chances"]], ch)
    assert got[..., P["fills"]].sum() == pytest.approx(sum((~X[t - 1] & X[t]).sum() for t in range(1, T_REG) if t % 720))             # every entrant counts once
    assert got[2, 1, P["out_start"]] == 1 and got[2, 9, P["out_start"]] == 0 and got[2, 9, P["out_games"]] == 1


def test_pairs_fade_at_their_own_rate():
    h = History(listings()); g = season(np.random.default_rng(0), 1)[0]; one = game_pairs(g.matrix(), g.available, g.started, nearness(h.roles(g.members, 2025))); h.add(g)
    k = game(2, 1, 2, "2024-11-02", np.random.default_rng(1)); two = game_pairs(k.matrix(), k.available, k.started, nearness(h.roles(k.members, 2025))); h.add(k)
    S = h.before(1, 2025, g.members)[2]; fade = np.where(np.arange(len(PAIR_STATS)) < 8, SLOW, FAST)
    np.testing.assert_allclose(S, one * fade + two); np.testing.assert_allclose(h.before(1, 2026, g.members)[2], 0.5 * S)


def test_without_evidence_the_league_rate(rows):
    r = rows[0]; k = rates(r.pairs, r.roles); pos = r.roles[:, :5] @ np.arange(5.0)
    np.testing.assert_allclose(k["fill"], LEAGUE_FILL[np.rint(np.abs(pos[:, None] - pos[None, :])).astype(int)]); assert (k["starts_gained"] == 0).all() and PRIOR_OPENINGS > 0


def test_vacancy_is_zero_with_everyone_there(rows):
    r = [r for r in rows if r.team_id == 2][3]; assert r.available.all(); assert (vacancy_inputs(r.feats, r.roles, r.pairs, r.available) == 0).all()
    gone = r.available.copy(); gone[1] = False; v = vacancy_inputs(r.feats, r.roles, r.pairs, gone)
    assert (v[:5, :3] == 0).all() and (v[5:, 0] == 1).all() and (v[5:, 1] < 0).all()


def test_the_game_log_is_this_seasons_earlier_games():
    games = [g for g in season(np.random.default_rng(0)) if g.team_id == 1]; h = History(listings()); ids = games[0].members
    for k, g in enumerate(games):
        past = h.past(1, 2025, ids[::-1]); assert past.shape == (k, 10, 2)                          # in the order asked for
        for q, e in enumerate(games[:k]):
            np.testing.assert_array_equal(past[q, :, 0], e.available[::-1]); np.testing.assert_array_equal(past[q, :, 1], e.started[::-1])
        h.add(g)
    assert h.past(1, 2025, [100, 999])[:, 1].sum() == 0 and h.past(1, 2026, ids).shape == (0, 10, 2)  # never listed; another season
    nxt = game(9, 1, 2, "2025-11-01", np.random.default_rng(5)); nxt.season = 2026; h.add(nxt); assert h.past(1, 2026, ids).shape == (1, 10, 2)
    half = game(10, 1, 2, "2025-11-02", np.random.default_rng(5)); half.season, half.complete = 2026, False; h.add(half); assert len(h.past(1, 2026, ids)) == 1


def test_like_context_against_a_plain_loop(rows):
    for r in [r for r in rows if r.team_id == 1][4:]:                                              # after two games without player 0
        gone = r.available.copy(); gone[[0, 6]] = False                                            # tonight as it was, and without two of the core
        for av in (r.available, gone):
            minutes = r.feats[:, F["minutes_long"]]; core = sorted(range(10), key=lambda k: (-minutes[k], r.members[k]))[:CORE]; want = np.zeros(10)
            for j in range(10):
                k = n = 0.0
                for age, g in enumerate(r.past[::-1]):
                    w = np.exp(-sum(g[c, 0] != av[c] for c in core)) * CONTEXT_FADE ** age
                    if w >= CONTEXT_FLOOR:
                        k += w * g[j, 1]; n += w * g[j, 0]
                want[j] = n / (n + CONTEXT_PRIOR) * (k / n - r.feats[j, F["local_rate"]]) if n else 0.0
            got = vacancy_inputs(r.feats, r.roles, r.pairs, av, r.members, r.past)[:, VACANCY.index("starts_like_context")]
            np.testing.assert_allclose(got, want, atol=1e-12); assert np.abs(got).max() > 0.01
    r = rows[0]; assert (like_context(r.feats, r.members, r.available, r.past) == 0).all()        # no earlier game
    f = np.zeros((10, len(FEATURES))); past = np.zeros((1, 10, 2), bool); past[0, :, 0] = True; past[0, :5, 1] = True; av = np.ones(10, bool); av[9] = False
    a, b = like_context(f, np.arange(10), av, past), like_context(f, np.arange(10)[::-1], av, past)   # equal minutes: the core is the eight smaller ids
    np.testing.assert_allclose(a[:5], 1 / (1 + CONTEXT_PRIOR)); np.testing.assert_allclose(b[:5], np.exp(-1.0) / (np.exp(-1.0) + CONTEXT_PRIOR))   # the player out tonight is in the core or not


def test_pair_inputs_by_hand(rows):
    r = rows[-1]; k = rates(r.pairs, r.roles); got = pair_rates(r.pairs, r.roles); near = nearness(r.roles); s = lambda n, i, j: r.pairs[i, j, P[n]]   # noqa: E731
    for i, j in ((0, 5), (3, 8), (9, 2)):
        apart = lambda a, b: 1 - s("together", a, b) / (s("seconds", a, b) + APART_S)             # noqa: E731
        assert got["depth_edge"][i, j] == pytest.approx(apart(i, j) * k["fill"][i, j] * k["plays_more"][i, j] + apart(j, i) * k["fill"][j, i] * k["plays_more"][j, i])
        assert got["conflict"][i, j] == pytest.approx(near[i, j] * (apart(i, j) + apart(j, i)))
        expected = s("seconds", i, j) * s("seconds", j, i) / (T_REG * s("compared", i, j))
        assert got["lift"][i, j] == pytest.approx(np.log((s("together", i, j) + APART_S) / (expected + APART_S)))
    W = pair_inputs(r.feats, r.roles, r.pairs); prev = r.feats[:, F["prev_started"]] > 0; both = np.outer(prev, prev); assert prev.sum() == 5 and W.shape == (10, 10, len(PAIR_HISTORY))
    np.testing.assert_allclose(W[..., 0], got["depth_edge"] * both); np.testing.assert_allclose(W[..., 1], got["depth_edge"] * ~both)
    np.testing.assert_allclose(W[..., 2], got["conflict"]); np.testing.assert_allclose(W[..., 3], got["lift"])
    np.testing.assert_allclose(W, W.transpose(1, 0, 2)); assert (W[np.arange(10), np.arange(10)] == 0).all()
    r = rows[0]; got = pair_rates(r.pairs, r.roles); pos = r.roles[:, :5] @ np.arange(5.0); steps = np.rint(np.abs(pos[:, None] - pos[None, :])).astype(int); off = ~np.eye(10, dtype=bool)
    np.testing.assert_allclose(got["depth_edge"][off], LEAGUE_FILL[steps][off]); np.testing.assert_allclose(got["conflict"][off], 2 * nearness(r.roles)[off]); assert (got["lift"] == 0).all()


def test_chart_is_the_law_by_hand(rows):
    c = some_chart(np.random.default_rng(1)); r = rows[7]; s = c.scores(r.feats, r.roles, r.pairs, r.available, np.array([.5, .2, .1]), r.members, r.past)
    W = pair_inputs(r.feats, r.roles, r.pairs); lp, Z = c.log_probs(s, r.roles, r.available, W)
    assert np.exp(lp).sum() == pytest.approx(1) and (Z[:, ~r.available] == 0).all() and (Z.sum(1) == 5).all(); u = {}
    for five in combinations(np.flatnonzero(r.available), 5):
        pos = [int(r.roles[k, :5].argmax()) for k in five]; pairs = list(combinations(pos, 2))
        u[five] = (s[list(five)].sum() + c.pair[:3] @ [sum(a == b for a, b in pairs), sum(a > 2 and b > 2 for a, b in pairs), sum(a < 2 and b < 2 for a, b in pairs)]
                   + sum(W[a, b] @ c.pair[3:] for a, b in combinations(five, 2)))
    z = np.logaddexp.reduce(list(u.values()))
    for q in (0, 17, len(Z) - 1):
        assert lp[q] == pytest.approx(u[tuple(np.flatnonzero(Z[q]))] - z)
    assert np.abs(lp - c.log_probs(s, r.roles, r.available)[0]).max() > 1e-3                        # the pair's own history counts


def test_fit_recovers_a_known_gradient_zero(rows):
    """At the fitted weights no small step improves the penalised likelihood."""
    ops = C.openings(rows); c = C.fit(ops, ridge=1.0); base = C.score(c, ops)["loss"].sum() + 0.5 * sum((x ** 2).sum() for x in (c.priority, c.vacancy, c.opponent, c.pair)); rng = np.random.default_rng(0)
    for _ in range(5):
        d = C.Chart(*(x + 1e-2 * rng.normal(size=x.shape) for x in (c.priority, c.vacancy, c.opponent, c.pair)), c.opponent_mean)
        assert C.score(d, ops)["loss"].sum() + 0.5 * sum((x ** 2).sum() for x in (d.priority, d.vacancy, d.opponent, d.pair)) > base
    assert c.vacancy[-1] != 0 and (c.pair[3:] != 0).all()                                          # the inputs of December 2026 carry weight
    p = C.fit(ops, ridge=1.0, vacancy=VACANCY[:2], pair=PAIR_HISTORY[2:]); assert (p.vacancy[2:] == 0).all() and (p.vacancy[:2] != 0).all() and (p.pair[3:5] == 0).all() and (p.pair[5:] != 0).all()
    q = C.fit(ops, ridge=1.0, vacancy=[], pair=[]); assert (q.vacancy == 0).all() and (q.pair[3:] == 0).all() and (q.pair[:3] != 0).all() and len(q.pair) == len(C.PAIR)


def test_save_and_load(tmp_path, rows):
    c = some_chart(np.random.default_rng(2)); c.save(tmp_path / "chart.json"); d = C.Chart.load(tmp_path / "chart.json")
    for a in ("priority", "vacancy", "opponent", "pair", "opponent_mean"):
        np.testing.assert_array_equal(getattr(c, a), getattr(d, a))
    text = (tmp_path / "chart.json").read_text(); assert json.loads(text)["constants"] == CONSTANTS and list(json.loads(text)["pair"]) == C.PAIR
    for old, new in (("place_open", "other"), ('"core": 8', '"core": 9'), ('"lift"', '"same_position_2"')):
        (tmp_path / "chart.json").write_text(text.replace(old, new)); pytest.raises(ValueError, C.Chart.load, tmp_path / "chart.json")
    for part, cut in (("priority", slice(0, 10)), ("priority", slice(1, None)), ("opponent", slice(0, -1)), ("pair", slice(0, 2)), ("vacancy", slice(1, None)),
                      ("pair", slice(1, None))):                                                   # not a leading part, or shorter than any chart's
        d = json.loads(text); d[part] = dict(list(d[part].items())[cut]); (tmp_path / "chart.json").write_text(json.dumps(d)); pytest.raises(ValueError, C.Chart.load, tmp_path / "chart.json")


def test_an_earlier_chart_gives_the_law_and_the_tables_it_gave(tmp_path):
    h = History(listings()); rows = list(walk(season(np.random.default_rng(0)), h)); new = some_chart(np.random.default_rng(6)); old = earlier(new, tmp_path / "chart.json")
    assert len(old.priority) == 11 and len(old.vacancy) == 5 and len(old.pair) == 3 and not old.pair_history and new.pair_history and old.features == FEATURES[:11]
    np.testing.assert_array_equal(old.priority, new.priority[:11]); np.testing.assert_array_equal(old.vacancy, new.vacancy[:5]); np.testing.assert_array_equal(old.pair, new.pair[:3])
    same = C.Chart(np.r_[new.priority[:11], np.zeros(3)], np.r_[new.vacancy[:5], np.zeros(3)], new.opponent, np.r_[new.pair[:3], np.zeros(4)], new.opponent_mean)   # the new inputs at zero
    a, b, c = history_table(old, rows), history_table(same, rows), history_table(new, rows)
    np.testing.assert_allclose(a.p_start, b.p_start, rtol=1e-12); np.testing.assert_allclose(a.priority, b.priority, rtol=1e-12); assert np.abs(a.p_start - c.p_start).max() > 1e-3
    k = list(a.columns).index("position")
    assert list(b.columns) == list(c.columns) == [*a.columns[:k], *PLAYED, *a.columns[k:-1], "starts_like_context", "first_game_back", "behind_missing", "p_start"]
    nxt = next_rows(h, rows); (cur, rep), (cur2, rep2) = current_tables(old, nxt), current_tables(same, nxt); added = ["depth_edge", "conflict", "lift"]
    np.testing.assert_allclose(cur.p_start_all_available, cur2.p_start_all_available, rtol=1e-12); np.testing.assert_allclose(rep.p_start_in_without_out, rep2.p_start_in_without_out, rtol=1e-12)
    k = list(cur.columns).index("position"); assert list(cur2.columns) == [*cur.columns[:k], *PLAYED, *cur.columns[k:]]
    assert not set(added) & set(rep.columns) and list(rep2.columns) == [*rep.columns[:10], *added, *rep.columns[10:]]
    ops = C.openings(rows); np.testing.assert_allclose(C.score(old, ops)["loss"], C.score(same, ops)["loss"], rtol=1e-12)
    old.save(tmp_path / "again.json"); d = json.loads((tmp_path / "again.json").read_text()); assert list(d["vacancy"]) == VACANCY[:5] and list(d["priority"]) == C.CLOCK


def test_the_chart_of_20_december_gives_the_law_and_the_tables_it_gave(tmp_path):
    """Fitted before recent play, a starter's first game back and who stands behind the missing: the chart in service until those."""
    h = History(listings()); rows = list(walk(season(np.random.default_rng(0)), h)); new = some_chart(np.random.default_rng(7))
    old = earlier(new, tmp_path / "chart.json", vacancy=6, pair=7, constants=CONSTANTS_20)
    assert len(old.priority) == 11 and len(old.vacancy) == 6 and old.pair_history and old.features == FEATURES[:11] and new.features == FEATURES
    same = C.Chart(np.r_[new.priority[:11], np.zeros(3)], np.r_[new.vacancy[:6], np.zeros(2)], new.opponent, new.pair, new.opponent_mean)
    a, b, c = (history_table(x, rows) for x in (old, same, new))
    np.testing.assert_allclose(a.p_start, b.p_start, rtol=1e-12); assert np.abs(a.p_start - c.p_start).max() > 1e-3
    assert not {*PLAYED, "first_game_back", "behind_missing"} & set(a.columns) and set(b.columns) - set(a.columns) == {*PLAYED, "first_game_back", "behind_missing"}
    for x in (b, c):                                                                               # the new inputs are not idle in these games
        assert x.first_game_back.max() > 0 and x.behind_missing.max() > 0 and x.game_score_short.std() > 0.1
    nxt = next_rows(h, rows); (cur, rep), (cur2, rep2) = current_tables(old, nxt), current_tables(same, nxt)
    np.testing.assert_allclose(cur.p_start, cur2.p_start, rtol=1e-12); np.testing.assert_allclose(cur.p_start_all_available, cur2.p_start_all_available, rtol=1e-12)
    np.testing.assert_allclose(rep.p_start_in_without_out, rep2.p_start_in_without_out, rtol=1e-12); assert list(rep.columns) == list(rep2.columns)
    ops = C.openings(rows); np.testing.assert_allclose(C.score(old, ops)["loss"], C.score(same, ops)["loss"], rtol=1e-12)
    old.save(tmp_path / "again.json"); d = json.loads((tmp_path / "again.json").read_text())
    assert list(d["priority"]) == C.CLOCK and list(d["vacancy"]) == VACANCY[:6] and list(d["pair"]) == C.PAIR


def test_recent_play_against_a_plain_loop():
    """Every earlier date's games the box score lists the player as available for, for any team, the rotation known or not."""
    games = season(np.random.default_rng(0)); games[4].complete = False                            # the rotation of one game is not known
    games[7].play[2] = np.nan                                                                       # on court, but not on the list
    moved = game(20, 2, 1, "2024-11-20", np.random.default_rng(4)); moved.members = moved.members.copy(); moved.members[9] = 105   # a player of team 1 now plays for team 2
    games.append(moved); h = History(listings()); rows = list(walk(games, h)); seen = 0
    for r in rows:
        for k, p in enumerate(r.members.tolist()):
            s, l = np.zeros(3), np.zeros(3)                                                        # noqa: E741
            for g in sorted((g for g in games if g.date < r.date and p in g.members.tolist()), key=lambda g: g.date):
                x = g.play[g.members.tolist().index(p)]
                if g.available[g.members.tolist().index(p)] and not np.isnan(x[0]):
                    s, l = s * np.exp(-1 / TAU_SHORT) + x, l * np.exp(-1 / TAU_LONG) + x           # noqa: E741
            want = [36 * (s[1] + GAME_SCORE_MINUTES * GAME_SCORE_RATE) / (s[0] + GAME_SCORE_MINUTES), 48 * l[2] / (l[0] + PLUS_MINUS_MINUTES), 48 * s[2] / (s[0] + PLUS_MINUS_MINUTES)]
            np.testing.assert_allclose(r.feats[k, [F[f] for f in PLAYED]], want, rtol=1e-12, atol=1e-12); seen += s[0] > 0
    assert seen > 100 and rows[0].feats[0, F["game_score_short"]] == pytest.approx(36 * GAME_SCORE_RATE) and rows[-1].feats[9, F["new_team"]] == 1
    np.testing.assert_allclose(C.priority_inputs(rows[-1].feats)[:, -3:], rows[-1].feats[:, -3:] / 10)


def test_first_game_back_by_hand():
    past = np.zeros((14, 6, 2), bool)
    past[:12, 0, 0] = True; past[[0, 3, 5, 7, 8, 9, 11], 0, 1] = True                             # out for the last two: 6 starts in his last ten games
    past[:13, 1, 0] = True; past[:13, 1, 1] = True                                                 # out for the last: started all thirteen before
    past[:, 2, 0] = True; past[5, 2, 0] = False; past[:, 2, 1] = True                              # missed an earlier game only
    past[[2, 3], 4, 0] = True; past[[2, 3], 4, 1] = True; past[[4, 5, 6, 7, 8, 9, 10, 11], 4, 0] = False   # two games, then out since
    av = np.ones(6, bool); av[5] = False                                                           # player 3 is new; player 5 is out tonight as well
    past[:13, 5, 0] = True
    np.testing.assert_allclose(first_game_back(past, av), [6 / 11, 10 / 11, 0, 0, 2 / 3, 0]); assert BACK_GAMES == 10
    assert (first_game_back(None, av) == 0).all() and (first_game_back(past[:0], av) == 0).all()
    f = np.zeros((6, len(FEATURES))); roles = np.tile(np.eye(6)[2], (6, 1)); pairs = np.zeros((6, 6, len(PAIR_STATS)))
    np.testing.assert_allclose(vacancy_inputs(f, roles, pairs, av, np.arange(6), past)[:, VACANCY.index("first_game_back")], first_game_back(past, av))
    assert (vacancy_inputs(f, roles, pairs, av)[:, VACANCY.index("first_game_back")] == 0).all()


def test_behind_the_missing_by_hand(rows):
    r = [r for r in rows if r.team_id == 1][3]; k = rates(r.pairs, r.roles); s = lambda n, i, j: r.pairs[i, j, P[n]]   # noqa: E731   player 0, a starter, is out
    E = edges(r.pairs, r.roles); np.testing.assert_allclose(E + E.T, pair_rates(r.pairs, r.roles)["depth_edge"], atol=1e-15)
    for gone in ([0], [0, 2]):
        av = r.available.copy(); av[gone] = False; want = np.zeros(10)
        for j in range(10):
            want[j] = sum((1 - s("together", i, j) / (s("seconds", i, j) + APART_S)) * k["fill"][i, j] * k["plays_more"][i, j] for i in gone if i != j)
        got = vacancy_inputs(r.feats, r.roles, r.pairs, av, r.members, r.past)[:, VACANCY.index("behind_missing")]
        np.testing.assert_allclose(got, want, rtol=1e-12); assert (got[5:] > 0).all()
    assert (vacancy_inputs(r.feats, r.roles, r.pairs, np.ones(10, bool))[:, VACANCY.index("behind_missing")] == 0).all()   # nobody missing


def test_tables():
    h = History(listings()); rows = list(walk(season(np.random.default_rng(0)), h)); c = some_chart(np.random.default_rng(4)); t = {"history": history_table(c, rows), "history_pairs": pairs_table(rows)}
    nxt = next_rows(h, rows); t["current"], t["replacements"] = current_tables(c, nxt); check(t)
    assert len(t["history"]) == 160 and len(t["current"]) == 20 and len(t["replacements"]) == 180 and len(t["history_pairs"]) == 13 * 45 + 3 * 36
    r = nxt[0]; gone = r.available.copy(); gone[3] = False; one = t["replacements"].query("team_id == 1 and out_person_id == 103").set_index("in_person_id").p_start_in_without_out
    W = pair_inputs(r.feats, r.roles, r.pairs); assert len(r.past) == 8
    lp, Z = c.log_probs(c.scores(r.feats, r.roles, r.pairs, gone, members=r.members, past=r.past), r.roles, gone, W); assert one[107] == pytest.approx(float(np.exp(lp) @ Z[:, 7])); assert one.sum() == pytest.approx(5)
    with pytest.raises(ValueError):
        check({**t, "current": pd.concat([t["current"]] * 2)})
    with pytest.raises(ValueError):
        check({**t, "history_pairs": pd.concat([t["history_pairs"]] * 2)})


def test_stored_inputs_reproduce_the_stored_chances():
    """What a reader does: the chance to start of every played game from the columns of history and history_pairs and the weights."""
    h = History(listings()); rows = list(walk(season(np.random.default_rng(0)), h)); c = some_chart(np.random.default_rng(8)); c.opponent[:] = 0; H, Q = history_table(c, rows), pairs_table(rows)
    assert (Q.person_id_a < Q.person_id_b).all() and Q.season.eq(2025).all() and str(Q.team_id.dtype) == str(Q.person_id_a.dtype) == "int64" and list(Q.columns[5:]) == PAIR_HISTORY
    for (game_id, team), d in H[H.available].groupby(["game_id", "team_id"]):
        ids = d.person_id.to_numpy(); at = {p: k for k, p in enumerate(ids)}; q = Q[(Q.game_id == game_id) & (Q.team_id == team)]; W = np.zeros((len(ids), len(ids), 4))
        for x in q.itertuples(index=False):
            W[at[x.person_id_a], at[x.person_id_b]] = W[at[x.person_id_b], at[x.person_id_a]] = [getattr(x, n) for n in PAIR_HISTORY]
        roles = np.zeros((len(ids), 6)); roles[np.arange(len(ids)), [["PG", "SG", "SF", "PF", "C"].index(p) for p in d.position]] = 1
        s = C.priority_inputs(d[FEATURES].to_numpy()) @ c.priority + d[VACANCY].to_numpy() @ c.vacancy; lp, Z = c.log_probs(s, roles, pair=W)
        np.testing.assert_allclose(np.exp(lp) @ Z, d.p_start, atol=1e-9); assert len(q) == len(ids) * (len(ids) - 1) // 2
    r = next_rows(h, rows)[0]; rep = current_tables(c, [r])[1].set_index(["out_person_id", "in_person_id"]); k = pair_rates(r.pairs, r.roles)
    for name in ("depth_edge", "conflict", "lift"):
        assert rep.loc[(103, 107), name] == rep.loc[(107, 103), name] == pytest.approx(k[name][3, 7])


def test_rosters_and_court():
    box = pd.DataFrame(dict(GAME_ID="g", TEAM_ID=1, PERSON_ID=[1, 2, 3, 4], POSITION=["G", "", "", ""], COMMENT=["", "DNP - Coach's Decision", "DND - Injury", ""], MIN=[30., None, 0, 12.],
                            PTS=[20, 0, 0, 4], FGM=[8, 0, 0, 2], FGA=[15, 0, 0, 3], FTM=[4, 0, 0, 0], FTA=[5, 0, 0, 0], OREB=[1, 0, 0, 1], DREB=[5, 0, 0, 2], AST=[6, 0, 0, 0],
                            STL=[2, 0, 0, 0], BLK=[0, 0, 0, 1], PF=[3, 0, 0, 1], TOV=[2, 0, 0, 0], PLUS_MINUS=[7., None, None, -3.]))
    r = rosters(box, pd.DataFrame(dict(GAME_ID="g", TEAM_ID=1, PERSON_ID=[4, 5]))).set_index("player_id")
    assert r.available.to_dict() == {1: True, 2: True, 3: False, 4: False, 5: False} and r.starter_box.sum() == 1
    assert r.loc[1, ["minutes", "game_score", "plus_minus"]].tolist() == pytest.approx([30, 17.5, 7]) and r.loc[2, ["minutes", "game_score", "plus_minus"]].tolist() == [0, 0, 0]
    assert r.loc[[3, 4, 5], ["minutes", "game_score", "plus_minus"]].isna().all().all()                # not available: no line, whatever the box score says
    X, p = court_matrix(np.array([0, 0, 100.]), np.array([100.5, 2880, 2880.]), np.array([7, 8, 9])); assert p.tolist() == [7, 8, 9] and X.sum(0).tolist() == [101, 2880, 2780] and not complete(X, 4)


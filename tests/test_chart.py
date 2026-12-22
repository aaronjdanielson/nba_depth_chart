"""Made-up games only: no hub, no network."""
import json
from collections import Counter
from itertools import combinations

import numpy as np
import pandas as pd
import pytest

from nba_depth_chart import chart as C
from nba_depth_chart.games import GAME_SCORE, PLAY, T_REG, Listings, complete, court_matrix, rosters
from nba_depth_chart.history import (FEATURES, HALF_S, PAIR_STATS, PRIOR, SLOW, FAST, Game, History, game_pairs, nearness, start_run, stint_numbers, walk)
from nba_depth_chart.replacement import (APART_S, BACK_GAMES, CONSTANTS, CONTEXT_FADE, CONTEXT_FLOOR, CONTEXT_PRIOR, CORE, LEAGUE_FILL, PAIR_HISTORY, PRIOR_OPENINGS,
                                         VACANCY, edges, first_game_back, like_context, pair_inputs, pair_rates, rates, vacancy_inputs)
from nba_depth_chart.tables import check, current_tables, history_table, next_rows, pairs_table

F = {f: k for k, f in enumerate(FEATURES)}; P = {p: k for k, p in enumerate(PAIR_STATS)}; POS = ["G", "G", "F", "F", "C", "G", "F", "C", "G-F", "F-C"]
HEIGHTS = ["6-1", "6-4", "6-7", "6-9", "7-0", "6-3", "6-8", "6-11", "6-5", "6-10"]
PLAYED = ["game_score_short", "plus_minus_long", "plus_minus_short"]           # the features of recent play
LAST = FEATURES[14:]                                                            # of the team's last game
# the constants of the chart of 20 December 2026, the first to save them
CONSTANTS_20 = ["league_fill", "prior_openings", "prior_games", "positions", "near_step", "apart_seconds", "game_seconds", "core", "context_fade", "context_prior",
                "context_floor"]
CONSTANTS_21 = [*CONSTANTS_20, "back_games", "back_prior", "game_score", "game_score_rate", "game_score_minutes", "plus_minus_minutes", "play_games"]   # and of 21 December
# numbers of a chart's own, as a chart fitted from 22 December 2026 may have them
OWN = {**CONSTANTS, "clock_games": [2.0, 25.0], "play_games": [2.0, 20.0], "clock_prior_games": 1.0, "near_step": 0.2, "apart_seconds": 150.0, "pair_fade": [0.93, 0.8],
       "pair_season": 0.25, "back_games": 3, "prior_games": 0.5, "context_fade": 0.95, "core": 6, "game_score_rate": 0.5, "game_score_minutes": 30.0, "plus_minus_minutes": 100.0}


def listings(teams=(1, 2)):
    ids = [100 * t + k for t in teams for k in range(10)]
    return Listings(pd.DataFrame(dict(player_id=ids, season=2024, position=POS * len(teams), height=HEIGHTS * len(teams))), pd.DataFrame(columns=["player_id", "position", "height"]))


def game(n, team, opp, date, rng, out=(), start=None):
    """Ten players, five start, one random swap a minute; minutes, game score and plus-minus of the box score, at random; the margin
    from the game's number, the same for both teams with the sign changed."""
    ids = 100 * team + np.arange(10); av = ~np.isin(np.arange(10), out); on = list(start if start is not None else np.flatnonzero(av)[:5]); X = np.zeros((T_REG, 10), bool); started = np.isin(np.arange(10), on)
    for m in range(48):
        X[60 * m:60 * (m + 1), on] = True
        bench = [k for k in np.flatnonzero(av) if k not in on]; on[rng.integers(5)] = int(rng.choice(bench))
    box = np.random.default_rng(1000 * team + n).normal(size=(10, 3)) * [0, 6, 8] + np.c_[X.sum(0) / 60, 0.37 * X.sum(0) / 60, np.zeros(10)]; box[~av] = np.nan
    return Game(f"00224{n:05d}", team, opp, 2025, pd.Timestamp(date), ids, av, started, X.sum(0), True, np.packbits(X, axis=0), box, X[HALF_S], X.sum(0) / 60,
                float((7 * n % 25 - 12) * (1 if team < opp else -1)))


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
    return C.Chart(rng.normal(size=len(C.PRIORITY)), rng.normal(size=len(VACANCY)), rng.normal(size=3), rng.normal(size=len(C.PAIR)), np.array([.4, .3, 0.]),
                   five=rng.normal(size=len(C.FIVE)))


def at_zero(chart, priority, vacancy, pair=len(C.PAIR)):
    """The chart with the inputs after the first ``priority``, ``vacancy`` and ``pair`` and every term of the whole five at zero."""
    cut = lambda w, n: np.r_[w[:n], np.zeros(len(w) - n)]                                          # noqa: E731
    return C.Chart(cut(chart.priority, priority), cut(chart.vacancy, vacancy), chart.opponent, cut(chart.pair, pair), chart.opponent_mean, five=np.zeros(len(C.FIVE)))


def earlier(chart, path, priority=11, vacancy=5, pair=3, constants=None):
    """The chart as one fitted before later inputs would have stored it: by default the first chart of this spoke (19 December
    2026), which saved no constants. None saved the terms of the whole five."""
    chart.save(path); d = json.loads(path.read_text()); del d["five"]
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
        new = game(int(g.game_id[-5:]), g.team_id, g.opponent, g.date, np.random.default_rng(99), start=[5, 6, 7, 8, 9])
        g.started, g.seconds, g.packed, g.half_five, g.stint_minutes, g.margin = new.started, new.seconds, new.packed, new.half_five, new.stint_minutes, 40.0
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


@pytest.mark.parametrize("numbers", [CONSTANTS, OWN])
def test_pairs_fade_at_their_own_rate(numbers):
    h = History(listings(), numbers); near = lambda g: nearness(h.roles(g.members, 2025), numbers["near_step"])            # noqa: E731
    g = season(np.random.default_rng(0), 1)[0]; one = game_pairs(g.matrix(), g.available, g.started, near(g)); h.add(g)
    k = game(2, 1, 2, "2024-11-02", np.random.default_rng(1)); two = game_pairs(k.matrix(), k.available, k.started, near(k)); h.add(k)
    S = h.before(1, 2025, g.members)[2]; fade = np.where(np.arange(len(PAIR_STATS)) < 8, *numbers["pair_fade"])
    np.testing.assert_allclose(S, one * fade + two); np.testing.assert_allclose(h.before(1, 2026, g.members)[2], numbers["pair_season"] * S)
    assert numbers["pair_fade"] == ([SLOW, FAST] if numbers is CONSTANTS else [0.93, 0.8]) and (numbers is CONSTANTS) == np.allclose(near(g), nearness(h.roles(g.members, 2025)))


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
    ctx = C.five_context(r.feats, r.roles, r.past); a = np.flatnonzero(r.available); f = C.five_inputs(Z[:, a], r.roles[a], ctx.within(a)) @ c.five
    lp5 = c.log_probs(s, r.roles, r.available, W, ctx)[0]; np.testing.assert_allclose(lp5, lp + f - np.logaddexp.reduce(lp + f), atol=1e-12)
    assert np.abs(lp5 - lp).max() > 1e-3 and len(ctx.starts) > 0 and np.isfinite(ctx.last_height)    # the five as a whole counts


def test_fit_recovers_a_known_gradient_zero(rows):
    """At the fitted weights no small step improves the penalised likelihood."""
    ops = C.openings(rows); c = C.fit(ops, ridge=1.0); parts = lambda x: (x.priority, x.vacancy, x.opponent, x.pair, x.five)  # noqa: E731
    pen = lambda x: C.score(x, ops)["loss"].sum() + 0.5 * sum((w ** 2).sum() for w in parts(x)); base = pen(c); rng = np.random.default_rng(0)   # noqa: E731
    for _ in range(5):
        p, v, o, q, f = (w + 1e-2 * rng.normal(size=w.shape) for w in parts(c)); assert pen(C.Chart(p, v, o, q, c.opponent_mean, five=f)) > base
    assert c.vacancy[-1] != 0 and (c.pair[3:] != 0).all() and (c.five != 0).all() and (c.priority[14:20] != 0).all()   # the inputs of December 2026 carry weight
    assert c.report["converged"] and 0 < c.report["steps"] <= c.report["maxiter"] == C.SOLVER_OPTIONS["maxiter"] and C.fit(ops, ridge=1.0, maxiter=3).report["maxiter"] == 3
    p = C.fit(ops, ridge=1.0, vacancy=VACANCY[:2], pair=PAIR_HISTORY[2:]); assert (p.vacancy[2:] == 0).all() and (p.vacancy[:2] != 0).all() and (p.pair[3:5] == 0).all() and (p.pair[5:] != 0).all()
    q = C.fit(ops, ridge=1.0, vacancy=[], pair=[], five=[]); assert (q.vacancy == 0).all() and (q.pair[3:] == 0).all() and (q.pair[:3] != 0).all() and len(q.pair) == len(C.PAIR)
    assert (q.five == 0).all() and len(q.five) == len(C.FIVE) and q.constants == CONSTANTS and C.fit(ops, ridge=1.0, constants=OWN).constants == OWN


def test_save_and_load(tmp_path, rows):
    c = some_chart(np.random.default_rng(2)); c.save(tmp_path / "chart.json"); d = C.Chart.load(tmp_path / "chart.json")
    for a in ("priority", "vacancy", "opponent", "pair", "opponent_mean", "five"):
        np.testing.assert_array_equal(getattr(c, a), getattr(d, a))
    text = (tmp_path / "chart.json").read_text(); assert json.loads(text)["constants"] == {**CONSTANTS, "dnp_reason_out": False} and list(json.loads(text)["pair"]) == C.PAIR
    assert list(json.loads(text)["five"]) == C.FIVE and d.constants == CONSTANTS
    assert not d.dnp_reason_out and not C.Chart.load(tmp_path / "chart.json").dnp_reason_out
    c.dnp_reason_out = True; c.save(tmp_path / "out.json"); assert C.Chart.load(tmp_path / "out.json").dnp_reason_out    # who was available goes with the weights
    for value in ('"dnp_reason_out": "yes"', '"dnp_reason_out": 1'):
        (tmp_path / "out.json").write_text(text.replace('"dnp_reason_out": false', value)); pytest.raises(ValueError, C.Chart.load, tmp_path / "out.json")
    for old, new in (("place_open", "other"), ('"lift"', '"same_position_2"'), ('"times_started"', '"times"'),                      # names not the code's
                     ('"game_seconds": 2880', '"game_seconds": 2881'), ('"half_second": 1441', '"half_second": 1440'), ('"margin_clip": 30.0', '"margin_clip": 20.0'),   # numbers of the data
                     ('"core": 8', '"core": 8, "cores": 9'), ('"core": 8', '"core": "8"'), ('"core": 8', '"core": true'), ('"near_step": 0.7', '"near_step": NaN'),
                     ('"pair_fade": [', '"pair_fade": [0.5, ')):                                    # a number the code does not know, or not of its form
        assert text.count(old) == 1; (tmp_path / "chart.json").write_text(text.replace(old, new)); pytest.raises(ValueError, C.Chart.load, tmp_path / "chart.json")
    c.constants = OWN; c.save(tmp_path / "own.json"); assert C.Chart.load(tmp_path / "own.json").constants == OWN                  # a chart's own numbers
    d = json.loads(text); del d["constants"]["core"]; (tmp_path / "chart.json").write_text(json.dumps(d)); assert C.Chart.load(tmp_path / "chart.json").constants == CONSTANTS   # one it lacks: the code's
    for part, cut in (("priority", slice(0, 10)), ("priority", slice(1, None)), ("opponent", slice(0, -1)), ("pair", slice(0, 2)), ("vacancy", slice(1, None)),
                      ("pair", slice(1, None)), ("five", slice(1, None))):                         # not a leading part, or shorter than any chart's
        d = json.loads(text); d[part] = dict(list(d[part].items())[cut]); (tmp_path / "chart.json").write_text(json.dumps(d)); pytest.raises(ValueError, C.Chart.load, tmp_path / "chart.json")
    d = json.loads(text); d["five"] = dict(list(d["five"].items())[:2]); (tmp_path / "chart.json").write_text(json.dumps(d)); assert len(C.Chart.load(tmp_path / "chart.json").five) == 2


def test_an_earlier_chart_gives_the_law_and_the_tables_it_gave(tmp_path):
    h = History(listings()); rows = list(walk(season(np.random.default_rng(0)), h)); new = some_chart(np.random.default_rng(6)); old = earlier(new, tmp_path / "chart.json")
    assert len(old.priority) == 11 and len(old.vacancy) == 5 and len(old.pair) == 3 and not old.pair_history and new.pair_history and old.features == FEATURES[:11]
    np.testing.assert_array_equal(old.priority, new.priority[:11]); np.testing.assert_array_equal(old.vacancy, new.vacancy[:5]); np.testing.assert_array_equal(old.pair, new.pair[:3])
    same = at_zero(new, 11, 5, 3)                                                                  # the new inputs at zero
    a, b, c = history_table(old, rows), history_table(same, rows), history_table(new, rows)
    np.testing.assert_allclose(a.p_start, b.p_start, rtol=1e-12); np.testing.assert_allclose(a.priority, b.priority, rtol=1e-12); assert np.abs(a.p_start - c.p_start).max() > 1e-3
    k = list(a.columns).index("position")
    assert list(b.columns) == list(c.columns) == [*a.columns[:k], *PLAYED, *LAST, *a.columns[k:-1], "starts_like_context", "first_game_back", "behind_missing", "p_start"]
    nxt = next_rows(h, rows); (cur, rep), (cur2, rep2) = current_tables(old, nxt), current_tables(same, nxt); added = ["depth_edge", "conflict", "lift"]
    np.testing.assert_allclose(cur.p_start_all_available, cur2.p_start_all_available, rtol=1e-12); np.testing.assert_allclose(rep.p_start_in_without_out, rep2.p_start_in_without_out, rtol=1e-12)
    k = list(cur.columns).index("position"); assert list(cur2.columns) == [*cur.columns[:k], *PLAYED, *LAST, *cur.columns[k:]]
    assert not set(added) & set(rep.columns) and list(rep2.columns) == [*rep.columns[:10], *added, *rep.columns[10:]]
    ops = C.openings(rows); np.testing.assert_allclose(C.score(old, ops)["loss"], C.score(same, ops)["loss"], rtol=1e-12)
    old.save(tmp_path / "again.json"); d = json.loads((tmp_path / "again.json").read_text()); assert list(d["vacancy"]) == VACANCY[:5] and list(d["priority"]) == C.CLOCK
    assert "five" not in d and not len(old.five) and old.constants == CONSTANTS


def test_the_chart_of_20_december_gives_the_law_and_the_tables_it_gave(tmp_path):
    """Fitted before recent play, a starter's first game back and who stands behind the missing: the chart in service until those."""
    h = History(listings()); rows = list(walk(season(np.random.default_rng(0)), h)); new = some_chart(np.random.default_rng(7))
    old = earlier(new, tmp_path / "chart.json", vacancy=6, pair=7, constants=CONSTANTS_20)
    assert len(old.priority) == 11 and len(old.vacancy) == 6 and old.pair_history and old.features == FEATURES[:11] and new.features == FEATURES
    assert not old.dnp_reason_out                                                                  # saved before the rule: every DNP was available
    same = at_zero(new, 11, 6)
    a, b, c = (history_table(x, rows) for x in (old, same, new))
    np.testing.assert_allclose(a.p_start, b.p_start, rtol=1e-12); assert np.abs(a.p_start - c.p_start).max() > 1e-3
    assert not {*PLAYED, "first_game_back", "behind_missing"} & set(a.columns) and set(b.columns) - set(a.columns) == {*PLAYED, *LAST, "first_game_back", "behind_missing"}
    for x in (b, c):                                                                               # the new inputs are not idle in these games
        assert x.first_game_back.max() > 0 and x.behind_missing.max() > 0 and x.game_score_short.std() > 0.1
    nxt = next_rows(h, rows); (cur, rep), (cur2, rep2) = current_tables(old, nxt), current_tables(same, nxt)
    np.testing.assert_allclose(cur.p_start, cur2.p_start, rtol=1e-12); np.testing.assert_allclose(cur.p_start_all_available, cur2.p_start_all_available, rtol=1e-12)
    np.testing.assert_allclose(rep.p_start_in_without_out, rep2.p_start_in_without_out, rtol=1e-12); assert list(rep.columns) == list(rep2.columns)
    ops = C.openings(rows); np.testing.assert_allclose(C.score(old, ops)["loss"], C.score(same, ops)["loss"], rtol=1e-12)
    old.save(tmp_path / "again.json"); d = json.loads((tmp_path / "again.json").read_text())
    assert list(d["priority"]) == C.CLOCK and list(d["vacancy"]) == VACANCY[:6] and list(d["pair"]) == C.PAIR and "five" not in d


def test_the_charts_of_21_december_give_the_law_and_the_tables_they_gave(tmp_path):
    """Fitted with recent play and the rule of who was available, before the team's last game, the shapes of the clock's inputs, the
    terms of the whole five and numbers of their own."""
    h = History(listings()); rows = list(walk(season(np.random.default_rng(0)), h)); new = some_chart(np.random.default_rng(10)); new.dnp_reason_out = True
    old = earlier(new, tmp_path / "chart.json", priority=14, vacancy=8, pair=7, constants=CONSTANTS_21 + ["dnp_reason_out"])
    assert len(old.priority) == 14 and not len(old.five) and old.dnp_reason_out and old.constants == CONSTANTS and old.features == FEATURES[:14]
    same = at_zero(new, 14, 8); a, b = history_table(old, rows), history_table(same, rows)
    np.testing.assert_allclose(a.p_start, b.p_start, rtol=1e-12); assert list(b.columns) == [*a.columns[:a.columns.get_loc("position")], *LAST, *a.columns[a.columns.get_loc("position"):]]
    nxt = next_rows(h, rows); (cur, rep), (cur2, rep2) = current_tables(old, nxt), current_tables(same, nxt)
    np.testing.assert_allclose(cur.p_start_all_available, cur2.p_start_all_available, rtol=1e-12); np.testing.assert_allclose(rep.p_start_in_without_out, rep2.p_start_in_without_out, rtol=1e-12)
    ops = C.openings(rows); np.testing.assert_allclose(C.score(old, ops)["loss"], C.score(same, ops)["loss"], rtol=1e-12)
    assert np.abs(C.score(new, ops)["loss"] - C.score(same, ops)["loss"]).max() > 1e-3


@pytest.mark.parametrize("numbers", [CONSTANTS, OWN])
def test_recent_play_against_a_plain_loop(numbers):
    """Every earlier date's games the box score lists the player as available for, for any team, the rotation known or not."""
    games = season(np.random.default_rng(0)); games[4].complete = False                            # the rotation of one game is not known
    games[7].play[2] = np.nan                                                                       # on court, but not on the list
    moved = game(20, 2, 1, "2024-11-20", np.random.default_rng(4)); moved.members = moved.members.copy(); moved.members[9] = 105   # a player of team 1 now plays for team 2
    games.append(moved); h = History(listings(), numbers); rows = list(walk(games, h)); seen = 0
    (short, long), rate, gm, pm = np.exp(-1 / np.array(numbers["play_games"])), numbers["game_score_rate"], numbers["game_score_minutes"], numbers["plus_minus_minutes"]
    for r in rows:
        for k, p in enumerate(r.members.tolist()):
            s, l = np.zeros(3), np.zeros(3)                                                        # noqa: E741
            for g in sorted((g for g in games if g.date < r.date and p in g.members.tolist()), key=lambda g: g.date):
                x = g.play[g.members.tolist().index(p)]
                if g.available[g.members.tolist().index(p)] and not np.isnan(x[0]):
                    s, l = s * short + x, l * long + x                                             # noqa: E741
            want = [36 * (s[1] + gm * rate) / (s[0] + gm), 48 * l[2] / (l[0] + pm), 48 * s[2] / (s[0] + pm)]
            np.testing.assert_allclose(r.feats[k, [F[f] for f in PLAYED]], want, rtol=1e-12, atol=1e-12); seen += s[0] > 0
    assert seen > 100 and rows[0].feats[0, F["game_score_short"]] == pytest.approx(36 * rate) and rows[-1].feats[9, F["new_team"]] == 1
    np.testing.assert_allclose(C.priority_inputs(rows[-1].feats)[:, 11:14], rows[-1].feats[:, 11:14] / 10)


@pytest.mark.parametrize("numbers", [CONSTANTS, OWN])
def test_the_clock_against_a_plain_loop(numbers):
    """Decayed averages of minutes, played and started over a player's complete games, pulled toward the league's mean of every
    earlier complete game."""
    games = season(np.random.default_rng(0)); games[4].complete = False; rows = list(walk(games, History(listings(), numbers)))
    (short, long), g0 = np.exp(-1 / np.array(numbers["clock_games"])), numbers["clock_prior_games"]; names = ["start_long", "start_short", "minutes_long", "played_long", "minutes_short"]
    for r in rows:
        done = [g for g in games if g.date < r.date and g.complete]
        ys = [np.array([sec / 60, sec > 0, st]) for g in done for av, st, sec in zip(g.available, g.started, g.seconds) if av]; prior = np.mean(ys, axis=0) if ys else PRIOR
        for k, p in enumerate(r.members.tolist()):
            s, ws, l, wl = np.zeros(3), 0.0, np.zeros(3), 0.0                                      # noqa: E741
            for g in (g for g in done if p in g.members.tolist() and g.available[g.members.tolist().index(p)]):
                q = g.members.tolist().index(p); y = np.array([g.seconds[q] / 60, g.seconds[q] > 0, g.started[q]])
                s, ws, l, wl = s * short + y, ws * short + 1, l * long + y, wl * long + 1           # noqa: E741
            a, b = (g0 * prior + s) / (g0 + ws), (g0 * prior + l) / (g0 + wl)
            np.testing.assert_allclose(r.feats[k, [F[n] for n in names]], [b[2], a[2], b[0], b[1], a[0]], rtol=1e-12, atol=1e-12)


def test_the_last_game_by_hand():
    """Who was promoted or pulled at half time of the team's last complete game, minutes in it against the long average, the last
    margin of any game, and the run of starts."""
    rng = np.random.default_rng(0); ids = 100 + np.arange(10); h = History(listings())
    g = [game(0, 1, 2, "2024-11-01", rng), game(1, 1, 2, "2024-11-02", rng, out=(6,), start=[0, 1, 2, 3, 5]), game(2, 1, 2, "2024-11-03", rng), game(3, 1, 2, "2025-11-01", rng)]
    g[1].half_five, g[1].stint_minutes, g[1].margin = np.isin(np.arange(10), [0, 1, 2, 5, 7]), np.arange(10) * 4.0, -40.0
    g[2].complete, g[2].margin, g[3].season = False, 3.0, 2026                                      # the rotation not known: only its margin counts
    f = h.before(1, 2025, ids)[0]; assert (f[:, [F[n] for n in LAST]] == 0).all()                  # no game yet
    for x in g[:3]:
        h.add(x)
    f = h.before(1, 2025, ids)[0]; col = lambda n: f[:, F[n]]; inc = np.isin(np.arange(10), [0, 1, 2, 3, 5]); there = np.arange(10) != 6   # noqa: E731
    assert col("prev_started").tolist() == inc.tolist() and col("promoted_half").tolist() == (np.arange(10) == 7).tolist() and col("pulled_half").tolist() == (np.arange(10) == 3).tolist()
    gap = np.arange(10) * 4.0 - col("minutes_long"); np.testing.assert_allclose(col("minutes_starter"), np.where(inc, gap, 0.0)); np.testing.assert_allclose(col("minutes_reserve"), np.where(~inc & there, gap, 0.0))
    assert col("margin_starter").tolist() == np.where(inc, 3.0, 0.0).tolist() and col("start_run").tolist() == [2, 2, 2, 2, 0, 1, 0, 0, 0, 0]
    x = f.copy(); x[:, F["margin_starter"]] = np.where(inc, -40.0, 0.0); got = C.priority_inputs(x)
    np.testing.assert_allclose(got[:, C.PRIORITY.index("margin_starter_10")], np.where(inc, -3.0, 0.0)); np.testing.assert_allclose(got[:, C.PRIORITY.index("start_run_log")], np.log1p(col("start_run")))
    np.testing.assert_allclose(got[:, C.PRIORITY.index("minutes_starter_10")], col("minutes_starter") / 10); assert got.shape == (10, len(C.PRIORITY))
    f = h.before(1, 2026, ids)[0]; assert (f[:, [F[n] for n in LAST]] == 0).all() and f[:, F["prev_started"]].sum() == 5   # a new season: nothing of the last
    h.add(g[3]); assert h.before(1, 2026, ids)[0][:, F["start_run"]].sum() == 5
    log = np.array([[1, 1], [0, 0], [1, 1], [1, 0], [1, 1], [0, 1], [1, 1]], bool); assert start_run(log) == 2 and start_run(log[:3]) == 2 and start_run(log[:0]) == 0


def test_stint_numbers():
    """On court when the second half begins, and regulation minutes, from the stints as they are (not rounded to seconds)."""
    half, minutes = stint_numbers([0, 1000.5, 1441, 0, 2800, 2900], [1441, 1500, 2880, 3000, 3100, 3000], [1, 2, 3, 4, 1, 5])
    assert half == {2, 3, 4} and minutes == pytest.approx({1: 1521 / 60, 2: 499.5 / 60, 3: 1439 / 60, 4: 48.0})           # no minutes in overtime


def test_the_five_as_a_whole_by_hand():
    rng = np.random.default_rng(3); pos = [0, 1, 4, 2, 3, 0, 2, 1, 4]; n = len(pos); roles = np.zeros((n, 6)); roles[np.arange(n), pos] = 1; roles[:, 5] = rng.normal(size=n)
    feats = np.zeros((n, len(FEATURES))); feats[:5, F["prev_started"]] = 1; past = np.zeros((4, n, 2), bool); past[..., 0] = True
    for g, five in enumerate(([0, 1, 2, 3, 4], [0, 1, 2, 3, 4], [0, 1, 2, 3, 5], [0, 1, 2])):     # the last with three starters known: not counted
        past[g, five, 1] = True
    ctx = C.five_context(feats, roles, past); Z = C.fives(n); got = C.five_inputs(Z, roles, ctx); seen = set()
    for q, z in enumerate(Z):
        five = tuple(np.flatnonzero(z).tolist()); guards, bigs = sum(pos[k] < 2 for k in five), sum(pos[k] > 2 for k in five); want = np.zeros(len(C.FIVE)); seen.add((guards, bigs))
        want[0] = -(roles[list(five), 5].sum() - roles[:5, 5].sum()) ** 2; want[1] = np.log1p({(0, 1, 2, 3, 4): 2, (0, 1, 2, 3, 5): 1}.get(five, 0))
        if (guards, bigs) in C.MAKEUP:
            want[2 + C.MAKEUP.index((guards, bigs))] = 1
        elif (guards, bigs) != (2, 1):
            want[-1] = 1
        np.testing.assert_allclose(got[q], want, atol=1e-12)
    assert {(2, 1), (1, 3)} <= seen and len(seen & set(C.MAKEUP)) >= 8                             # the base, another make-up, and most of those named
    sub = np.array([0, 1, 2, 3, 5, 6]); np.testing.assert_allclose(C.five_inputs(C.fives(6), roles[sub], ctx.within(sub)), got[~Z[:, [4, 7, 8]].any(1)])
    f = feats.copy(); f[4, F["prev_started"]] = 0; assert (C.five_inputs(Z, roles, C.five_context(f, roles, past))[:, 0] == 0).all()   # the last five not all listed
    assert (C.five_inputs(Z, roles, None) == 0).all() and C.five_context(feats, roles, None).starts == {}


def test_a_chart_walks_and_writes_with_its_own_numbers():
    """A chart's numbers go into the walk, the openings and the tables; the code's numbers give other ones."""
    rows, mine = list(walk(season(np.random.default_rng(0)), History(listings()))), list(walk(season(np.random.default_rng(0)), History(listings(), OWN)))
    c = some_chart(np.random.default_rng(11)); own = some_chart(np.random.default_rng(11)); own.constants = OWN
    i = [k for k, x in enumerate(mine) if x.team_id == 1][4]; r = mine[i]; assert not r.available[0]                      # a starter of the last game is out
    assert not np.allclose(rows[i].feats, r.feats) and not np.allclose(rows[i].pairs, r.pairs)
    v = vacancy_inputs(r.feats, r.roles, r.pairs, r.available, r.members, r.past, OWN); w = vacancy_inputs(r.feats, r.roles, r.pairs, r.available, r.members, r.past)
    assert not np.allclose(v, w) and not np.allclose(pair_inputs(r.feats, r.roles, r.pairs, OWN), pair_inputs(r.feats, r.roles, r.pairs))
    t = history_table(own, mine).query(f"game_id == '{r.game_id}' and team_id == {r.team_id}"); np.testing.assert_allclose(t[VACANCY].to_numpy(), v)
    o = next(o for o in C.openings(mine, OWN) if o.key == (r.game_id, r.team_id)); np.testing.assert_allclose(o.vacancy, v[r.available]); np.testing.assert_allclose(o.pair, pair_inputs(r.feats, r.roles, r.pairs, OWN)[np.ix_(r.available, r.available)])
    q = pairs_table(mine, OWN).query(f"game_id == '{r.game_id}' and team_id == {r.team_id}"); assert np.abs(q[PAIR_HISTORY].to_numpy() - pairs_table(mine).query(f"game_id == '{r.game_id}' and team_id == {r.team_id}")[PAIR_HISTORY].to_numpy()).max() > 1e-3
    assert np.abs(history_table(own, mine).p_start - history_table(c, mine).p_start).max() > 1e-3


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
    lp, Z = c.log_probs(c.scores(r.feats, r.roles, r.pairs, gone, members=r.members, past=r.past), r.roles, gone, W, C.five_context(r.feats, r.roles, r.past))
    assert one[107] == pytest.approx(float(np.exp(lp) @ Z[:, 7])); assert one.sum() == pytest.approx(5)
    with pytest.raises(ValueError):
        check({**t, "current": pd.concat([t["current"]] * 2)})
    with pytest.raises(ValueError):
        check({**t, "history_pairs": pd.concat([t["history_pairs"]] * 2)})


def test_stored_inputs_reproduce_the_stored_chances():
    """What a reader does: the chance to start of every played game from the columns of history and history_pairs and the weights."""
    h = History(listings()); rows = list(walk(season(np.random.default_rng(0)), h)); c = some_chart(np.random.default_rng(8)); c.opponent[:] = 0; H, Q = history_table(c, rows), pairs_table(rows)
    assert (Q.person_id_a < Q.person_id_b).all() and Q.season.eq(2025).all() and str(Q.team_id.dtype) == str(Q.person_id_a.dtype) == "int64" and list(Q.columns[5:]) == PAIR_HISTORY
    seen = 0
    for (game_id, team), e in H.groupby(["game_id", "team_id"]):
        d = e[e.available]; ids = d.person_id.to_numpy(); at = {p: k for k, p in enumerate(ids)}; q = Q[(Q.game_id == game_id) & (Q.team_id == team)]; W = np.zeros((len(ids), len(ids), 4))
        for x in q.itertuples(index=False):
            W[at[x.person_id_a], at[x.person_id_b]] = W[at[x.person_id_b], at[x.person_id_a]] = [getattr(x, n) for n in PAIR_HISTORY]
        roles = np.zeros((len(ids), 6)); roles[np.arange(len(ids)), [["PG", "SG", "SF", "PF", "C"].index(p) for p in d.position]] = 1; roles[:, 5] = (d.height_in - 78.2) / 3.3
        last = e[e.prev_started > 0].height_in; last = ((last - 78.2) / 3.3).sum() if len(last) == 5 else np.nan    # the five terms: from the team's last five,
        done = H[(H.team_id == team) & (H.season == e.season.iloc[0]) & (H.game_date < e.game_date.iloc[0]) & H.started.notna()]   # and the fives of earlier games
        starts = Counter(tuple(sorted(at[p] for p in five)) for five in (set(g.person_id[g.started.astype(bool)]) for _, g in done.groupby("game_id")) if len(five) == 5 and five <= set(at))
        s = C.priority_inputs(d[FEATURES].to_numpy()) @ c.priority + d[VACANCY].to_numpy() @ c.vacancy; lp, Z = c.log_probs(s, roles, pair=W, five=C.FiveContext(last, dict(starts)))
        np.testing.assert_allclose(np.exp(lp) @ Z, d.p_start, atol=1e-9); assert len(q) == len(ids) * (len(ids) - 1) // 2; seen += np.isfinite(last) and len(starts) > 0
    assert seen > 5
    r = next_rows(h, rows)[0]; rep = current_tables(c, [r])[1].set_index(["out_person_id", "in_person_id"]); k = pair_rates(r.pairs, r.roles)
    for name in ("depth_edge", "conflict", "lift"):
        assert rep.loc[(103, 107), name] == rep.loc[(107, 103), name] == pytest.approx(k[name][3, 7])


def test_rosters_and_court():
    notes = ["", "DNP - Coach's Decision", "DND - Injury", "", "DNP - Injury/Illness", "DNP - Rest", "DNP_LEAGUE_SUSPENSION", "dnp - injury/illness", "INACTIVE - Coach's Decision"]
    z = [0] * 5
    box = pd.DataFrame(dict(GAME_ID="g", TEAM_ID=1, PERSON_ID=[1, 2, 3, 4, 6, 7, 8, 9, 10], POSITION=["G"] + [""] * 8, COMMENT=notes, MIN=[30., None, 0, 12., None, 0, None, 3., None],
                            PTS=[20, 0, 0, 4, *z], FGM=[8, 0, 0, 2, *z], FGA=[15, 0, 0, 3, *z], FTM=[4, 0, 0, 0, *z], FTA=[5, 0, 0, 0, *z], OREB=[1, 0, 0, 1, *z], DREB=[5, 0, 0, 2, *z],
                            AST=[6, 0, 0, 0, *z], STL=[2, 0, 0, 0, *z], BLK=[0, 0, 0, 1, *z], PF=[3, 0, 0, 1, *z], TOV=[2, 0, 0, 0, *z], PLUS_MINUS=[7., None, None, -3., *[None] * 5]))
    inactive = pd.DataFrame(dict(GAME_ID="g", TEAM_ID=1, PERSON_ID=[4, 5]))
    r = rosters(box, inactive).set_index("player_id"); s = rosters(box, inactive, dnp_reason_out=True).set_index("player_id")
    assert r.available.to_dict() == {1: True, 2: True, 3: False, 4: False, 5: False, 6: True, 7: True, 8: True, 9: True, 10: False} and r.starter_box.sum() == 1
    assert s.available.to_dict() == {**r.available.to_dict(), 6: False, 7: False, 8: False}          # a DNP with a reason: out; the coach's decision, or playing: not
    assert r.loc[1, ["minutes", "game_score", "plus_minus"]].tolist() == pytest.approx([30, 17.5, 7]) and r.loc[2, ["minutes", "game_score", "plus_minus"]].tolist() == [0, 0, 0]
    assert r.loc[[3, 4, 5], ["minutes", "game_score", "plus_minus"]].isna().all().all()                # not available: no line, whatever the box score says
    assert s.loc[[6, 7, 8]].minutes.isna().all() and r.loc[[6, 7, 8]].minutes.eq(0).all() and s.loc[9].minutes == 3
    X, p = court_matrix(np.array([0, 0, 100.]), np.array([100.5, 2880, 2880.]), np.array([7, 8, 9])); assert p.tolist() == [7, 8, 9] and X.sum(0).tolist() == [101, 2880, 2780] and not complete(X, 4)


def test_a_box_line_with_impossible_minutes_is_left_out():
    """Minutes outside [0, 70] are a recording error: none of the line's numbers is used (the walk skips it), and who could play
    is as before."""
    box = pd.DataFrame(dict(GAME_ID="g", TEAM_ID=1, PERSON_ID=[1, 2, 3, 4], POSITION="", COMMENT=["", "", "", "DNP - Coach's Decision"], MIN=[70., 75., -2., None],
                            **dict.fromkeys(GAME_SCORE, 1.0), PLUS_MINUS=5.))
    r = rosters(box, pd.DataFrame(dict(GAME_ID="g", TEAM_ID=1, PERSON_ID=[5]))).set_index("player_id")
    assert r.available.to_dict() == {1: True, 2: True, 3: True, 4: True, 5: False}
    assert r.loc[[2, 3, 5], PLAY].isna().all().all() and r.loc[1, PLAY].tolist() == pytest.approx([70, sum(GAME_SCORE.values()), 5]) and r.loc[4, "minutes"] == 0


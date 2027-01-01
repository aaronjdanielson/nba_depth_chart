"""Each player's window (history.window) and the network that reads it (net.py), on the made-up games of test_chart."""
import json
from itertools import combinations

import numpy as np
import pandas as pd
import pytest

from nba_depth_chart import chart as C, net as N
from nba_depth_chart.history import WINDOW, WINDOW_DAYS, WINDOW_ENTRIES, History, Row, walk, window
from nba_depth_chart.replacement import PAIR_HISTORY, pair_inputs, vacancy_inputs
from nba_depth_chart.tables import check, current_tables, history_table, next_rows, start_probabilities, state_cut, state_tables, state_walk, window_table
from test_chart import game, listings, rows, season, some_chart  # noqa: F401 (the fixture)
from test_net import some_net, with_net

E = {n: k for k, n in enumerate(WINDOW_ENTRIES)}


def with_window(rng, net, hw=3, scale=1.0):
    net.U, net.f = rng.normal(size=(WINDOW * len(WINDOW_ENTRIES), hw)) * 0.3, rng.normal(size=hw)
    net.Pe = rng.normal(size=(2 * hw, net.P.shape[1])) * scale
    return net


def listed(g, rng):
    """A list that is not the walk's own numbers: one more player named and counted out, box starters and minutes of its own."""
    m = len(g.members); g.listed = np.stack([np.ones(m), ~g.available, rng.random(m) < 0.5, rng.uniform(0, 40, m) * g.available], 1).astype(float)
    return g


def test_the_window_by_hand():
    rng = np.random.default_rng(0); games = [listed(g, rng) for g in season(rng, 13)]; got = {(r.game_id, r.team_id): r for r in walk(games, History(listings()))}
    by = {t: [g for g in games if g.team_id == t] for t in (1, 2)}
    for t in (1, 2):
        for n, g in enumerate(by[t]):
            r = got[(g.game_id, t)]; w = window(r); past = by[t][max(0, n - WINDOW):n]; assert w.shape == (len(g.members), WINDOW, len(WINDOW_ENTRIES))
            lead = WINDOW - len(past); assert (w[:, :lead, E["missing"]] == 1).all() and (w[:, :lead, :-1] == 0).all() and (w[:, lead:, E["missing"]] == 0).all()
            for k, p in enumerate(past, start=lead):                                               # the oldest first; the last slot is the team's last game
                np.testing.assert_array_equal(w[:, k, :4], np.c_[p.listed[:, :3], p.listed[:, 3] / 48.0])
                assert np.allclose(w[:, k, E["days"]], np.log1p((g.date - p.date).days) / np.log(WINDOW_DAYS))
    late = got[(by[1][12].game_id, 1)]; assert len(late.recent) == WINDOW and late.recent[0][0] == by[1][2].date     # only the last ten are kept


def test_a_player_the_list_does_not_name_and_a_new_season():
    rng = np.random.default_rng(1); games = season(rng, 4)
    for g in games:
        listed(g, rng); g.listed[9, 0] = 0.0                                                       # the tenth player is on court but not on the list
    more = [game(k, t, 3 - t, f"2025-11-{k + 1:02d}", rng) for k in range(2) for t in (1, 2)]
    for g in more:
        g.season, g.game_id = 2026, "00225" + g.game_id[5:]
    got = list(walk(games + more, History(listings())))
    w = window(got[-5]); assert (w[9, -3:, :4] == 0).all() and (w[9, -3:, E["days"]] > 0).all() and (w[0, -3:, E["on_list"]] == 1).all()
    first, second = (r for r in got if r.season == 2026 and r.team_id == 1)
    assert first.recent == () and (window(first)[:, :, E["missing"]] == 1).all()                    # the season before is not in the window
    w = window(second); assert (w[:, :-1, E["missing"]] == 1).all() and (w[:, -1, E["on_list"]] == 1).all()
    np.testing.assert_allclose(w[:, -1, E["minutes_48"]], more[0].seconds / 60 / 48)               # a game made by hand: the walk's own numbers


def test_no_result_reaches_a_window_of_its_date():
    a, b = season(np.random.default_rng(0)), season(np.random.default_rng(0)); rng = np.random.default_rng(5)
    for g in b[-2:]:
        listed(g, rng)
    for x, y in zip(walk(a, History(listings())), walk(b, History(listings()))):
        np.testing.assert_array_equal(window(x), window(y))
    r = x; later = Row(r.game_id, r.team_id, 0, r.season, r.date, r.members, r.available, r.feats, r.roles, r.pairs, recent=r.recent,
                                                            as_of=r.date + pd.Timedelta(days=3))
    d = window(later) - window(r); assert (d[:, :, [0, 1, 2, 3, 5]] == 0).all() and (d[:, -len(r.recent):, E["days"]] > 0).all()      # only the days move with the date


def test_the_window_is_the_law_by_hand(rows):
    rng = np.random.default_rng(3); c = with_net(some_chart(rng), with_window(rng, some_net(rng))); r = rows[11]; a = np.flatnonzero(r.available); assert c.window
    v = vacancy_inputs(r.feats, r.roles, r.pairs, r.available, r.members, r.past); W = pair_inputs(r.feats, r.roles, r.pairs); ctx = C.five_context(r.feats, r.roles, r.past)
    x = np.concatenate([C.priority_inputs(r.feats), v, r.roles], 1); h = (x - c.net.mean) / c.net.scale; s = window(r); n = c.net
    g = np.tanh(s.reshape(len(s), -1) @ n.U + n.f); np.testing.assert_allclose(n.encode(s), g)
    lin = C.Chart(c.priority, c.vacancy, c.opponent, c.pair, c.opponent_mean, five=c.five); s0 = lin.scores(r.feats, r.roles, r.pairs, r.available, None, r.members, r.past)
    lp0, Z = lin.log_probs(s0, r.roles, r.available, W, ctx); u = {}
    for q, five in enumerate(combinations(a, 5)):
        player = sum(n.a @ np.tanh(h[j] @ n.W + n.b) for j in five)
        pair = sum(n.c @ np.tanh(np.r_[h[i] + h[j], h[i] * h[j], W[i, j]] @ n.P + np.r_[g[i] + g[j], g[i] * g[j]] @ n.Pe + n.e) for i, j in combinations(five, 2))
        u[five] = lp0[q] + player + pair
    z = np.logaddexp.reduce(list(u.values())); sc = c.scores(r.feats, r.roles, r.pairs, r.available, None, r.members, r.past)
    lp, _ = c.log_probs(sc, r.roles, r.available, W, ctx, x, s); np.testing.assert_allclose(lp, [u[f] - z for f in combinations(a, 5)], atol=1e-10)
    np.testing.assert_allclose(start_probabilities(c, r, r.available), np.exp(lp) @ Z)
    pytest.raises(ValueError, c.log_probs, sc, r.roles, r.available, W, ctx, x)                     # no windows for a network that reads them
    plain = with_net(lin, N.Net(n.mean, n.scale, n.W, n.b, n.a, n.P, n.e, n.c)); assert not plain.window
    assert np.abs(lp - plain.log_probs(sc, r.roles, r.available, W, ctx, x)[0]).max() > 1e-3        # the window counts
    zero = with_net(lin, N.Net(n.mean, n.scale, n.W, n.b, n.a, n.P, n.e, n.c, {}, n.U, n.f, n.Pe * 0))
    np.testing.assert_allclose(zero.log_probs(sc, r.roles, r.available, W, ctx, x, s)[0], plain.log_probs(sc, r.roles, r.available, W, ctx, x)[0], atol=1e-13)


def test_the_gradient_with_a_window_is_exact(rows):
    ops = C.openings(rows); assert all(o.window.shape == (len(o.started), WINDOW, len(WINDOW_ENTRIES)) for o in ops)
    base = N.fit(ops, C.fit(ops, ridge=1.0), steps=3, ridge=1.0); data = N._Data(ops, base.opponent_mean, base.net.mean, base.net.scale, window=True)
    sh = N._shapes(data.d, data.k, data.p, window=True); rng = np.random.default_rng(6); n = sum(int(np.prod(s)) for s in sh.values()); th = rng.normal(0, 0.3, n)
    f, g = N.objective(th, data, sh, 1e-2, 1.0, 0.1); new = np.arange(n - sum(int(np.prod(sh[k])) for k in N.NEW), n)
    for q in np.r_[rng.choice(n, 30, replace=False), rng.choice(new, 30, replace=False)]:
        e = np.zeros_like(th); e[q] = 1e-3; num = (N.objective(th + e, data, sh, 1e-2, 1.0, 0.1)[0] - N.objective(th - e, data, sh, 1e-2, 1.0, 0.1)[0]) / 2e-3
        assert num == pytest.approx(g[q], abs=1e-5 * max(1.0, abs(num)))


def test_the_window_fit_starts_at_its_chart_and_improves_on_it(rows, tmp_path):
    ops = C.openings(rows); base = N.fit(ops, C.fit(ops, ridge=1.0), steps=20, ridge=1.0); s0 = C.score(base, ops)["loss"]
    data = N._Data(ops, base.opponent_mean, base.net.mean, base.net.scale, window=True); sh = N._shapes(data.d, data.k, data.p, window=True)
    th0 = N.window_start(sh, base); still = N.window_chart(th0, sh, base); assert still.window and (still.net.Pe == 0).all() and (still.net.f == 0).all() and still.net.U.any()
    np.testing.assert_allclose(C.score(still, ops)["loss"], s0, atol=1e-12)                        # before a step it is the chart's own law
    assert not np.allclose(N._unpack(N.window_start(sh, base, seed=2), sh)["U"], still.net.U)       # the seed draws the window's first weights
    c = N.fit_window(ops, base, steps=40, ridge=1.0, seed=2); assert c.report["seed"] == 2 and c.report["window_penalty"] == N.WINDOW_PENALTY and c.net.Pe.any()
    flat = lambda x: np.concatenate([np.r_[x.priority, x.vacancy, x.opponent], np.r_[x.pair, x.five], x.net.W.ravel(), x.net.b, x.net.a, x.net.P.ravel(), x.net.e, x.net.c,   # noqa: E731
                                     x.net.Pe.ravel(), x.net.U.ravel(), x.net.f])
    np.testing.assert_array_equal(flat(still), th0)
    assert N.objective(flat(c), data, sh, N.PENALTY, 1.0)[0] < N.objective(N.window_start(sh, base, seed=2), data, sh, N.PENALTY, 1.0)[0]
    pytest.raises(ValueError, N.fit_window, ops, c); pytest.raises(ValueError, N.fit_window, ops, C.fit(ops, ridge=1.0))       # from one chart with a network, no window
    c.save(tmp_path / "chart.json"); d = C.Chart.load(tmp_path / "chart.json"); assert d.window
    for k in ("U", "f", "Pe", "W", "P"):
        np.testing.assert_array_equal(getattr(c.net, k), getattr(d.net, k))
    np.testing.assert_array_equal(C.score(c, ops)["loss"], C.score(d, ops)["loss"]); text = (tmp_path / "chart.json").read_text()
    assert json.loads(text)["net"]["window"]["entries"] == WINDOW_ENTRIES and "window" not in base.net.to_dict()
    for change in (lambda w: w["entries"].reverse(), lambda w: w.update(games=WINDOW + 1), lambda w: w["U"].pop(), lambda w: w["Pe"].pop(), lambda w: w["f"].__setitem__(0, float("nan"))):
        dd = json.loads(text); change(dd["net"]["window"]); (tmp_path / "bad.json").write_text(json.dumps(dd)); pytest.raises(ValueError, C.Chart.load, tmp_path / "bad.json")


def test_an_ensemble_reads_the_window_in_every_member_or_none(rows, tmp_path):
    rng = np.random.default_rng(8); a, b = (with_net(some_chart(rng), with_window(rng, some_net(rng))) for _ in range(2)); plain = with_net(some_chart(rng), some_net(rng))
    two = C.Chart(a.priority, a.vacancy, a.opponent, a.pair, a.opponent_mean, five=a.five, net=a.net, members=[a, b]); assert two.window
    ops = C.openings(rows); sa, sb, s2 = (C.score(c, ops)["loss"] for c in (a, b, two)); np.testing.assert_allclose(s2, -np.log((np.exp(-sa) + np.exp(-sb)) / 2), atol=1e-12)
    two.save(tmp_path / "chart.json"); np.testing.assert_array_equal(history_table(C.Chart.load(tmp_path / "chart.json"), rows).p_start, history_table(two, rows).p_start)
    mixed = C.Chart(a.priority, a.vacancy, a.opponent, a.pair, a.opponent_mean, five=a.five, net=a.net, members=[a, plain]); mixed.save(tmp_path / "mixed.json")
    pytest.raises(ValueError, C.Chart.load, tmp_path / "mixed.json")


def test_the_window_tables():
    rng = np.random.default_rng(9); games = [listed(g, rng) for g in season(rng, 13)]; h = History(listings()); rows = list(walk(games, h))
    c = with_net(some_chart(rng), with_window(rng, some_net(rng))); hist, w = history_table(c, rows), window_table(rows)
    assert list(w.columns[:4]) == ["game_id", "team_id", "person_id", "as_of_date"] and len(w.columns) == 4 + WINDOW * (1 + len(WINDOW_ENTRIES))
    r = rows[-1]; mine = w[(w.game_id == r.game_id) & (w.team_id == r.team_id)]; x = window(r)
    got = mine[[f"{n}_{k + 1}" for k in range(WINDOW) for n in WINDOW_ENTRIES]].to_numpy()          # in the order the network reads them
    np.testing.assert_array_equal(got, x.reshape(len(x), -1)); assert (mine.as_of_date == r.date).all() and (mine.game_date_10 == r.recent[-1][0]).all()
    first = w[w.game_id == rows[0].game_id]; assert first.game_date_1.isna().all() and (first.missing_10 == 1).all()
    days = np.log1p((mine.as_of_date - mine.game_date_3).dt.days) / np.log(WINDOW_DAYS); np.testing.assert_allclose(days, mine.days_3)      # the reader's own count of the days
    nxt = next_rows(h, rows, "2024-11-20"); cur, rep = current_tables(c, nxt); cw = window_table(nxt, "current")
    assert list(cw.columns[:3]) == ["team_id", "person_id", "as_of_date"] and (cw.as_of_date == pd.Timestamp("2024-11-20")).all()
    dates = ["as_of_date"] + [f"game_date_{k + 1}" for k in range(WINDOW)]; assert {str(x[n].dtype) for x in (w, cw) for n in dates} == {"datetime64[us]"}      # as history's game_date
    assert (cw.game_date_10 == rows[-1].date).all() and np.allclose(cw.days_10, np.log1p(7) / np.log(WINDOW_DAYS))
    check({"history": hist, "history_window": w, "current": cur, "replacements": rep, "current_window": cw})
    pytest.raises(ValueError, check, {"history": hist, "history_window": w.iloc[1:]}); pytest.raises(ValueError, check, {"history_window": w})
    other = current_tables(c, next_rows(h, rows, "2024-11-25"))[0]; assert np.abs(other.p_start - cur.p_start).max() > 1e-6       # the chance moves with the date
    assert next_rows(h, rows)[0].as_of == rows[-1].date + pd.Timedelta(days=1)                      # by default the day after the last game
    plain = with_net(some_chart(rng), some_net(rng)); a, b = current_tables(plain, nxt)[0], current_tables(plain, next_rows(h, rows, "2024-11-25"))[0]
    np.testing.assert_array_equal(a.p_start, b.p_start)                                            # a chart without a window does not read the date


def test_the_state_before_a_game_has_its_windows():
    rng = np.random.default_rng(10); games = [listed(g, rng) for g in season(rng, 12)]; c = with_net(some_chart(rng), with_window(rng, some_net(rng)))
    pairs = [(s, r) for s, r in state_walk(games, History(listings()), {2025}) if s is not None]
    a, b = history_table(c, [state_cut(s, r) for s, r in pairs]), history_table(c, [r for _, r in pairs]); np.testing.assert_array_equal(a.p_start, b.p_start)
    for s, r in pairs[-4:]:
        np.testing.assert_array_equal(window(s), window(r)); assert s.as_of == r.date and s.date < r.date
    cur, _ = state_tables(c, pairs); w = window_table([s for s, _ in pairs], "current"); assert len(w) == len(cur) and (w.person_id.to_numpy() == cur.person_id.to_numpy()).all()

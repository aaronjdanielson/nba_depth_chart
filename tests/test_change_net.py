"""The networks beside the every-change law (change_net.py)."""
import json

import numpy as np
import pytest

from nba_depth_chart import change as K, change_net as CN, entry as E
from nba_depth_chart.chart import priority_inputs
from nba_depth_chart.history import FEATURES, PAIR_STATS
from nba_depth_chart.replacement import CONSTANTS, PAIR_HISTORY, pair_inputs, vacancy_inputs
from test_change import by_hand, events as linear_events
from test_entry import walked  # noqa: F401  (a fixture)

NC = len(CN.chart_names())


def some_net(rng, scale=0.3):
    sh = CN._shapes(); f = lambda s: rng.normal(size=s) * scale                                                        # noqa: E731
    return CN.ChangeNet(rng.normal(size=len(K.BASE)), 0.5 + rng.random(len(K.BASE)), rng.normal(size=NC), 0.5 + rng.random(NC),
                        f(sh["W"]), f(sh["b"]), f(sh["a"]), f(sh["P"]), f(sh["e"]), f(sh["c"]))


def net_events(rng, n=120):
    out = []
    for e in linear_events(rng, n):
        b = len(e.bench); e.r = rng.normal(size=(b, NC)); e.r_out = rng.normal(size=(e.k, NC)); e.history_out = rng.normal(size=(b, e.k, len(PAIR_HISTORY)))
        e.left = np.arange(100, 100 + e.k); out.append(e)
    return out


def test_the_chart_inputs_of_the_changes_by_hand():
    r, g, plain, _ = by_hand()
    from collections import Counter
    fouls = {(g.game_id, 1, 102): np.array([100, 200, 300, 400, 500]), (g.game_id, 1, 105): np.array([150, 180]), (g.game_id, 1, 106): np.arange(790, 796)}
    scores = {g.game_id: (2, np.array([50, 800, 850]), np.array([3, -10, -12]))}
    ev = K.game_events(r, g, CONSTANTS, fouls, {}, scores, Counter(), net=True)
    assert [e.t for e in ev] == [e.t for e in plain] and all(e.r is None for e in plain)
    for a, b in zip(ev, plain):
        np.testing.assert_array_equal(a.base, b.base); np.testing.assert_array_equal(a.came_in, b.came_in)
    v = vacancy_inputs(r.feats, r.roles, r.pairs, r.available, r.members, r.past, CONSTANTS); R = np.concatenate([priority_inputs(r.feats), v, r.roles], 1)
    Q = pair_inputs(r.feats, r.roles, r.pairs, CONSTANTS); e = ev[3]; b = (e.bench - 100).tolist(); o = [2, 6]
    assert e.left.tolist() == [102, 106] and R.shape[1] == NC
    np.testing.assert_allclose(e.r, R[b]); np.testing.assert_allclose(e.r_out, R[o]); np.testing.assert_allclose(e.history_out, Q[np.ix_(b, o)])


def test_the_networks_part_by_hand():
    rng = np.random.default_rng(1); net = some_net(rng); n, k = 6, 2
    base, r, ro, qh = rng.normal(size=(n, len(K.BASE))), rng.normal(size=(n, NC)), rng.normal(size=(k, NC)), rng.normal(size=(n, k, len(PAIR_HISTORY)))
    rho = np.array([1.0, 0.0, 0.0, 1.0]); got = net.part(base, rho, r, ro, qh)
    for j in range(n):
        x = (base[j] - net.mx) / net.sx; rj = (r[j] - net.mr) / net.sr; want = np.tanh(np.r_[x, rho, rj] @ net.W + net.b) @ net.a
        for i in range(k):
            ri = (ro[i] - net.mr) / net.sr; want += np.tanh(np.r_[ri + rj, ri * rj, qh[j, i], rho] @ net.P + net.e) @ net.c
        assert abs(got[j] - want) < 1e-12


def test_the_gradient():
    rng = np.random.default_rng(2); ev = net_events(rng); sc = CN.scale(ev); data = CN._Data(ev, sc); ridge = K.ridge_vector()
    n = len(K.NAMES) + sum(int(np.prod(s)) for s in CN._shapes().values()); th = rng.normal(size=n) * 0.2
    f, g = CN.objective(th, data, ridge, 1e-3); h = 1e-6
    for q in rng.choice(n, 150, replace=False):
        e = np.zeros(n); e[q] = h; num = (CN.objective(th + e, data, ridge, 1e-3)[0] - CN.objective(th - e, data, ridge, 1e-3)[0]) / (2 * h)
        assert abs(num - g[q]) < 1e-6 + 1e-5 * abs(num)


def test_the_start_is_the_linear_law_and_the_fit_lowers_the_objective():
    rng = np.random.default_rng(3); ev = net_events(rng); lin = K.fit(ev); sc = CN.scale(ev); data = CN._Data(ev, sc); ridge = K.ridge_vector()
    th0 = CN.start(lin); f0, _ = CN.objective(th0, data, ridge, CN.PENALTY)
    G = [g[:5] for g in K._groups(ev)]; fl, _ = K._objective(lin.weights, G, len(ev), ridge)
    assert abs(f0 - fl - 0.5 * CN.PENALTY * float(th0[len(K.NAMES):] @ th0[len(K.NAMES):])) < 1e-6      # float32 pair sums in change._groups
    law = CN.fit(ev, lin, steps=40); assert law.net is not None and law.report["mean_loss"] < f0 and law.report["steps"] <= 40
    s = K.score(law, ev)
    for e, x in zip(ev[:30], s["loss"][:30]):                   # the batched loss is that of the set that came in, as set_chances gives it
        Z, p = law.set_chances(e.base, e.regimes, e.k, e.pairs, e.net_inputs()); assert abs(-np.log(p[(Z == e.came_in).all(1)][0]) - x) < 1e-10
    with pytest.raises(ValueError, match="chart inputs"):
        law.scores(ev[0].base, ev[0].regimes)


def test_save_and_load(tmp_path):
    rng = np.random.default_rng(4); law = K.Change(rng.normal(size=len(K.NAMES)) * 0.1, dict(CONSTANTS), True, dict(chart="c1"), some_net(rng))
    law.save(tmp_path / "change.json"); back = K.Change.load(tmp_path / "change.json"); e = net_events(rng, 1)[0]
    np.testing.assert_allclose(back.chances(e.base, e.regimes, e.k, e.pairs, e.net_inputs()), law.chances(e.base, e.regimes, e.k, e.pairs, e.net_inputs()), rtol=1e-14)
    d = json.loads((tmp_path / "change.json").read_text()); assert d["net"]["chart"] == "c1" and d["net"]["chart_inputs"] == CN.chart_names()
    u = np.array(d["net"]["unlisted_history"]["values"]); assert u.shape == (5, 5, len(PAIR_HISTORY))
    for a in range(5):                                          # with no history, the pair's cH depends on the two position steps alone
        for b in range(5):
            roles = np.zeros((2, 6)); roles[0, a] = roles[1, b] = 1.0; roles[:, 5] = rng.normal(size=2)
            np.testing.assert_allclose(pair_inputs(np.zeros((2, len(FEATURES))), roles, np.zeros((2, 2, len(PAIR_STATS))), CONSTANTS)[0, 1], u[a, b], atol=1e-15)
    d["net"]["chart_inputs"] = d["net"]["chart_inputs"][::-1]; (tmp_path / "bad.json").write_text(json.dumps(d))
    with pytest.raises(ValueError, match="not this code's"):
        K.Change.load(tmp_path / "bad.json")


def test_the_build_tables_carry_the_entry_inputs(walked):
    from nba_depth_chart.tables import RAW, change_columns, check, in_game_tables
    rows, h = walked; rng = np.random.default_rng(7); law = K.Change(rng.normal(size=len(K.NAMES)), dict(CONSTANTS), net=some_net(rng))
    entry = E.Entry(rng.normal(size=len(E.NAMES)), dict(CONSTANTS)); rep, own = in_game_tables(entry, rows, law); check({"history_replacements": rep, "history_own": own})
    pc, oc = change_columns(law); assert set(RAW[0]) <= set(pc) and set(RAW[1]) <= set(oc) and set(pc) <= set(rep.columns) and set(oc) <= set(own.columns)
    lin, _ = in_game_tables(entry, rows, K.Change(law.weights, dict(CONSTANTS))); np.testing.assert_array_equal(rep[lin.columns].to_numpy(), lin.to_numpy())
    r = next(x for x in reversed(rows) if x.available.sum() >= 8); a = np.flatnonzero(r.available); M = r.members; c = E.counted(r.feats, r.roles, r.pairs, CONSTANTS)
    d = rep[(rep.game_id == r.game_id) & (rep.team_id == r.team_id)].set_index(["out_person_id", "in_person_id"])
    o = own[(own.game_id == r.game_id) & (own.team_id == r.team_id)].set_index("person_id")
    for i in a[:3]:
        for j in a[3:6]:
            np.testing.assert_allclose(d.loc[(M[i], M[j]), RAW[0]].to_numpy(float), np.r_[c.leave[i, j], c.stay[j, i]], rtol=1e-12)
        np.testing.assert_allclose(o.loc[M[i], RAW[1]].to_numpy(float), c.own[i], rtol=1e-12)


def test_the_state_entries_carry_the_entry_inputs_once():
    from test_chart import some_chart
    from test_state import pairs_and_rows
    from nba_depth_chart.tables import check, entries_table, state_entries
    pairs, _ = pairs_and_rows(); rng = np.random.default_rng(8); c = some_chart(rng)
    law = K.Change(rng.normal(size=len(K.NAMES)), dict(CONSTANTS), net=some_net(rng)); entry = E.Entry(rng.normal(size=len(E.NAMES)), dict(CONSTANTS))
    ent = state_entries(entry, c, pairs, law); check({"state_history_entries": ent}); assert not ent.columns.duplicated().any() and set(E.NAMES) <= set(ent.columns)
    s, r = pairs[-1]; t = entries_table(entry, c, [s], law); mine = ent[ent.game_id == r.game_id]
    x = mine.merge(t, on=["team_id", "out_person_id", "in_person_id"], suffixes=("", "_e")); assert len(x) == len(t)
    for n in E.NAMES:
        np.testing.assert_array_equal(x[n].to_numpy(), x[n + "_e"].to_numpy())

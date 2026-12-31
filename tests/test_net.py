"""The learned energy beside the chart's (net.py), on the made-up games of test_chart."""
import json
from itertools import combinations

import numpy as np
import pytest

from nba_depth_chart import chart as C, net as N
from nba_depth_chart.replacement import PAIR_HISTORY, pair_inputs, vacancy_inputs
from nba_depth_chart.tables import history_table, start_probabilities
from test_chart import rows, some_chart  # noqa: F401 (the fixture)


def some_net(rng, n=len(N.names()), hp=4, hq=3, scale=1.0):
    return N.Net(rng.normal(size=n), rng.uniform(0.5, 2, n), rng.normal(size=(n, hp)) * 0.3, rng.normal(size=hp), rng.normal(size=hp) * scale,
                 rng.normal(size=(2 * n + len(PAIR_HISTORY), hq)) * 0.3, rng.normal(size=hq), rng.normal(size=hq) * scale)


def with_net(chart, net):
    return C.Chart(chart.priority, chart.vacancy, chart.opponent, chart.pair, chart.opponent_mean, five=chart.five, net=net)


def test_the_networks_are_the_law_by_hand(rows):
    rng = np.random.default_rng(3); c = with_net(some_chart(rng), some_net(rng)); r = rows[7]; a = np.flatnonzero(r.available); ob = np.array([.5, .2, .1])
    v = vacancy_inputs(r.feats, r.roles, r.pairs, r.available, r.members, r.past); W = pair_inputs(r.feats, r.roles, r.pairs); ctx = C.five_context(r.feats, r.roles, r.past)
    x = np.concatenate([C.priority_inputs(r.feats), v, r.roles], 1); h = (x - c.net.mean) / c.net.scale
    lin = C.Chart(c.priority, c.vacancy, c.opponent, c.pair, c.opponent_mean, five=c.five); s0 = lin.scores(r.feats, r.roles, r.pairs, r.available, ob, r.members, r.past)
    lp0, Z = lin.log_probs(s0, r.roles, r.available, W, ctx); u = {}
    for q, five in enumerate(combinations(a, 5)):                                                       # the linear energy, then each network by hand
        assert tuple(np.flatnonzero(Z[q])) == five
        player = sum(c.net.a @ np.tanh(h[j] @ c.net.W + c.net.b) for j in five)
        pair = sum(c.net.c @ np.tanh(np.r_[h[i] + h[j], h[i] * h[j], W[i, j]] @ c.net.P + c.net.e) for i, j in combinations(five, 2))
        u[five] = lp0[q] + player + pair
    z = np.logaddexp.reduce(list(u.values())); lp, Z2 = c.log_probs(c.scores(r.feats, r.roles, r.pairs, r.available, ob, r.members, r.past), r.roles, r.available, W, ctx, x)
    np.testing.assert_array_equal(Z, Z2); np.testing.assert_allclose(lp, [u[f] - z for f in combinations(a, 5)], atol=1e-10)
    assert np.abs(lp - lp0).max() > 1e-2                                                               # the networks count
    assert np.allclose(start_probabilities(c, r, r.available, ob), np.exp(lp) @ Z) and np.allclose(c.net_inputs(r.feats, r.roles, v), x)
    pytest.raises(ValueError, c.log_probs, c.scores(r.feats, r.roles, r.pairs, r.available), r.roles, r.available, W, ctx)   # no inputs for the network


def test_output_weights_at_zero_give_the_chart_without_them(rows):
    rng = np.random.default_rng(4); c = some_chart(rng); z = with_net(c, some_net(rng, scale=0.0))
    for r in rows[4:9]:
        np.testing.assert_allclose(start_probabilities(z, r, r.available), start_probabilities(c, r, r.available), atol=1e-13)
    np.testing.assert_allclose(history_table(z, rows).p_start, history_table(c, rows).p_start, atol=1e-13)


def test_save_and_load(tmp_path, rows):
    rng = np.random.default_rng(5); c = with_net(some_chart(rng), some_net(rng)); c.save(tmp_path / "chart.json"); d = C.Chart.load(tmp_path / "chart.json")
    for k in ("mean", "scale", "W", "b", "a", "P", "e", "c"):
        np.testing.assert_array_equal(getattr(c.net, k), getattr(d.net, k))
    np.testing.assert_array_equal(history_table(c, rows).p_start, history_table(d, rows).p_start)
    text = (tmp_path / "chart.json").read_text(); assert json.loads(text)["net"]["inputs"] == N.names() and C.Chart.load(tmp_path / "chart.json").net is not None
    for change in (lambda n: n["inputs"].reverse(), lambda n: n.update(pair_inputs=PAIR_HISTORY[:-1]), lambda n: n["player"]["W"].pop(),          # not the code's
                   lambda n: n["pair"]["c"].append(1.0), lambda n: n["scale"].__setitem__(0, 0.0), lambda n: n["mean"].__setitem__(0, float("nan"))):
        dd = json.loads(text); change(dd["net"]); (tmp_path / "bad.json").write_text(json.dumps(dd)); pytest.raises(ValueError, C.Chart.load, tmp_path / "bad.json")
    dd = json.loads(text); dd["five"] = dict(list(dd["five"].items())[:2]); (tmp_path / "bad.json").write_text(json.dumps(dd))
    pytest.raises(ValueError, C.Chart.load, tmp_path / "bad.json")                                     # a network beside a chart without every input
    some_chart(rng).save(tmp_path / "plain.json"); assert C.Chart.load(tmp_path / "plain.json").net is None and "net" not in json.loads((tmp_path / "plain.json").read_text())


def test_the_gradient_is_exact(rows):
    ops = C.openings(rows); base = C.fit(ops, ridge=1.0); data = N._Data(ops, base.opponent_mean); sh = N._shapes(data.d, data.k, data.p)
    rng = np.random.default_rng(6); th = N.start(sh, base) + rng.normal(0, 0.2, sum(int(np.prod(s)) for s in sh.values())); f, g = N.objective(th, data, sh, 1e-2, 1.0)
    for q in rng.choice(len(th), 40, replace=False):
        e = np.zeros_like(th); e[q] = 1e-3; num = (N.objective(th + e, data, sh, 1e-2, 1.0)[0] - N.objective(th - e, data, sh, 1e-2, 1.0)[0]) / 2e-3
        assert num == pytest.approx(g[q], abs=1e-5 * max(1.0, abs(num)))              # a step well above float32's rounding of the five's weights


def test_the_fit_starts_at_the_chart_and_improves_on_it(rows, tmp_path):
    ops = C.openings(rows); base = C.fit(ops, ridge=1.0); data = N._Data(ops, base.opponent_mean); sh = N._shapes(data.d, data.k, data.p); th = N.start(sh, base)
    t = N._unpack(th, sh); assert (t["a"] == 0).all() and (t["c"] == 0).all() and np.allclose(t["wl"], np.r_[base.priority, base.vacancy, base.opponent])
    s0 = C.score(base, ops)["loss"]; at0 = N._Data(ops, base.opponent_mean); zero = N.Net(at0.mu, at0.sd, t["W"], t["b"], t["a"], t["P"], t["e"], t["c"])
    np.testing.assert_allclose(C.score(with_net(base, zero), ops)["loss"], s0, atol=1e-12)                # the start is the chart
    c = N.fit(ops, base, steps=40, ridge=1.0); assert c.net is not None and c.report["steps"] <= 40 and c.report["start"] == base.report
    assert N.objective(np.concatenate([np.r_[c.priority, c.vacancy, c.opponent], np.r_[c.pair, c.five], c.net.W.ravel(), c.net.b, c.net.a, c.net.P.ravel(), c.net.e, c.net.c]),
                       data, sh, N.PENALTY, 1.0)[0] < N.objective(th, data, sh, N.PENALTY, 1.0)[0]
    c.save(tmp_path / "chart.json"); np.testing.assert_allclose(C.score(C.Chart.load(tmp_path / "chart.json"), ops)["loss"], C.score(c, ops)["loss"], atol=1e-12)
    pytest.raises(ValueError, N.fit, ops, C.Chart(base.priority[:11], base.vacancy, base.opponent, base.pair, base.opponent_mean, five=base.five))


def ensemble(*charts):
    c = charts[0]
    return C.Chart(c.priority, c.vacancy, c.opponent, c.pair, c.opponent_mean, five=c.five, net=c.net, members=list(charts))


def test_an_ensemble_averages_its_members_chances(rows):
    rng = np.random.default_rng(7); a, b = (with_net(some_chart(rng), some_net(rng)) for _ in range(2)); ob = np.array([.5, .2, .1])
    one, two = ensemble(a), ensemble(a, b)
    for r in rows[4:9]:
        np.testing.assert_allclose(start_probabilities(one, r, r.available, ob), start_probabilities(a, r, r.available, ob), atol=1e-13)
        v = vacancy_inputs(r.feats, r.roles, r.pairs, r.available, r.members, r.past); W = pair_inputs(r.feats, r.roles, r.pairs)
        ctx = C.five_context(r.feats, r.roles, r.past); x = a.net_inputs(r.feats, r.roles, v)
        pa, Z = a.log_probs(a.scores(r.feats, r.roles, r.pairs, r.available, ob, r.members, r.past), r.roles, r.available, W, ctx, x)
        pb, _ = b.log_probs(b.scores(r.feats, r.roles, r.pairs, r.available, ob, r.members, r.past), r.roles, r.available, W, ctx, x)
        s = two.scores(r.feats, r.roles, r.pairs, r.available, ob, r.members, r.past); assert s.shape == (len(r.members), 2)
        lp, Z2 = two.log_probs(s, r.roles, r.available, W, ctx, x); np.testing.assert_array_equal(Z, Z2)
        np.testing.assert_allclose(np.exp(lp), (np.exp(pa) + np.exp(pb)) / 2, atol=1e-14)                 # the mean of the chances, not of the energies
        np.testing.assert_allclose(start_probabilities(two, r, r.available, ob), (np.exp(pa) + np.exp(pb)) / 2 @ Z, atol=1e-13)
        pytest.raises(ValueError, two.log_probs, s[:, 0], r.roles, r.available, W, ctx, x)              # one member's scores are not the ensemble's
    ops = C.openings(rows); sa, sb, s2 = (C.score(c, ops)["loss"] for c in (a, b, two))
    np.testing.assert_allclose(s2, -np.log((np.exp(-sa) + np.exp(-sb)) / 2), atol=1e-12); np.testing.assert_allclose(C.score(one, ops)["loss"], sa, atol=1e-13)
    h, ha, hb = (history_table(c, rows) for c in (two, a, b)); np.testing.assert_allclose(h.priority, (ha.priority + hb.priority) / 2, atol=1e-13)


def test_an_ensemble_saved_and_loaded(tmp_path, rows):
    rng = np.random.default_rng(8); a, b, c = (with_net(some_chart(rng), some_net(rng)) for _ in range(3)); e = ensemble(a, b, c)
    a.report, b.report = dict(seed=0), dict(seed=1); e.save(tmp_path / "chart.json"); d = C.Chart.load(tmp_path / "chart.json")
    assert len(d.members) == 3 and [m.report for m in d.members[:2]] == [dict(seed=0), dict(seed=1)]
    np.testing.assert_array_equal(history_table(e, rows).p_start, history_table(d, rows).p_start)
    text = (tmp_path / "chart.json").read_text(); raw = json.loads(text)
    assert raw["average"] == "chances" and "priority" not in raw and "net" not in raw and all("net" in m for m in raw["members"])
    for change in (lambda x: x.update(average="energies"), lambda x: x.update(members=[]), lambda x: x.update(priority=x["members"][0]["priority"]),
                   lambda x: x["members"][1].pop("net"), lambda x: x["members"][2]["priority"].pop("minutes_short_48")):
        dd = json.loads(text); change(dd); (tmp_path / "bad.json").write_text(json.dumps(dd)); pytest.raises(ValueError, C.Chart.load, tmp_path / "bad.json")


def test_a_seed_draws_other_networks(rows):
    ops = C.openings(rows); base = C.fit(ops, ridge=1.0); data = N._Data(ops, base.opponent_mean); sh = N._shapes(data.d, data.k, data.p)
    t0, t1 = N._unpack(N.start(sh, base), sh), N._unpack(N.start(sh, base, seed=1), sh)
    assert not np.allclose(t0["W"], t1["W"]) and np.array_equal(t0["wl"], t1["wl"]) and (t1["a"] == 0).all()
    np.testing.assert_array_equal(N.start(sh, base, seed=0), N.start(sh, base))
    c = N.fit(ops, base, steps=5, ridge=1.0, seed=1); assert c.report["seed"] == 1 and c.net.report["seed"] == 1
    assert "seed" not in N.fit(ops, base, steps=5, ridge=1.0).report                                  # seed 0's report as before

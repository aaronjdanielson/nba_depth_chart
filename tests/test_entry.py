"""The entry law: its inputs and events by hand, its law, its fit, its weights on disk and its table. No hub, no network."""
import json
from collections import Counter
from itertools import combinations

import numpy as np
import pandas as pd
import pytest

from nba_depth_chart import chart as C, entry as E
from nba_depth_chart.games import PERIOD_S, T_REG
from nba_depth_chart.history import PAIR_STATS, Game, History, Row, nearness, walk
from nba_depth_chart.replacement import CONSTANTS, _apart_edge, pair_rates, rates
from nba_depth_chart.tables import IN_GAME, check, entries_table, in_game_tables, next_rows
from test_chart import F, OWN, listings, season, some_chart


@pytest.fixture
def walked():
    """(rows, history) of a made-up season of two teams."""
    h = History(listings()); rows = list(walk(season(np.random.default_rng(0)), h))
    return rows, h


def test_the_walk_with_its_games_gives_the_same_rows():
    a = list(walk(season(np.random.default_rng(0)), History(listings())))
    b = list(walk(season(np.random.default_rng(0)), History(listings()), with_games=True))
    assert len(a) == len(b) and all(g.game_id == r.game_id and g.team_id == r.team_id for r, g in b)
    for x, (y, _) in zip(a, b):
        np.testing.assert_array_equal(x.feats, y.feats); np.testing.assert_array_equal(x.pairs, y.pairs); np.testing.assert_array_equal(x.past, y.past)


def test_inputs_by_hand(walked):
    """Each input against its definition, for two leaving, two staying and a bench of three."""
    r = walked[0][-1]; k = OWN; c = E.counted(r.feats, r.roles, r.pairs, k); out, stay, bench = [0, 3], [1, 2, 4], [5, 7, 9]
    rt = rates(r.pairs, r.roles, k); apart, edge = _apart_edge(r.pairs, rt, k); pr = pair_rates(r.pairs, r.roles, k); near = nearness(r.roles, k["near_step"])
    big, guard = r.roles[:, 3] + r.roles[:, 4], r.roles[:, 0] + r.roles[:, 1]; x = E.inputs(c, out, stay, bench)
    for q, j in enumerate(bench):
        p = min(max(r.feats[j, F["start_long"]], 0.01), 0.99)
        want = [sum(np.log(max(rt["fill"][i, j], E.FLOOR)) for i in out), sum(near[i, j] for i in out), sum(apart[i, j] for i in out),
                sum(np.log(rt["plays_more"][i, j]) for i in out), sum(edge[i, j] for i in out), sum(pr["lift"][j, s] for s in stay),
                sum(pr["conflict"][j, s] for s in stay), big[j] * sum(big[s] for s in stay), guard[j] * sum(guard[s] for s in stay),
                r.feats[j, F["minutes_long"]] / 48, np.log(p / (1 - p)), r.feats[j, F["played_long"]], r.feats[j, F["minutes_short"]] / 48]
        np.testing.assert_allclose(x[q], want, rtol=1e-12, atol=1e-12)
    own = C.priority_inputs(r.feats)[:, [C.PRIORITY.index(n) for n in E.OWN]]                     # the chart's inputs of the same names
    np.testing.assert_allclose(c.own, own, rtol=1e-12)
    assert E.inputs(c, [0, 1, 2, 3, 4], [], bench)[:, len(E.LEAVE):len(E.LEAVE) + len(E.STAY)].tolist() == [[0.0] * len(E.STAY)] * 3


def made_up_game(X, started, available):
    """A played game of ten players with the rotation X (T_REG, 10)."""
    ids = 100 + np.arange(10)
    return Game("0022400001", 1, 2, 2025, pd.Timestamp("2024-11-01"), ids, available, started, X.sum(0), True, np.packbits(X, axis=0), None, X[1441], X.sum(0) / 60, 3.0)


def test_events_by_hand():
    """First exits of starters, with what is left out and why."""
    changes = {100: ({0}, {5}),                                    # 0 leaves for 5: the bench is 5 .. 9
               200: ({5}, {0}),                                    # 0 comes back: no starter leaves for the first time
               PERIOD_S: ({1}, {6}),                               # 1 leaves as a period begins: left out, and 1 has gone
               800: ({2, 3}, {7, 8}),                              # 2 and 3 leave for 7 and 8, with 6 on court: the bench is 5, 7, 8, 9
               900: ({6}, {1}),                                    # 1 comes back
               1000: ({4}, {5}),                                   # 4 leaves for 5: the bench is 5, 6, 9
               1100: ({7}, {4}),
               1200: ({1}, {9})}                                   # 1 leaves again: not a first exit
    X = np.zeros((T_REG, 10), bool); on = {0, 1, 2, 3, 4}
    for t in range(T_REG):
        if t in changes:
            gone, came = changes[t]; on = (on - gone) | came
        X[t, sorted(on)] = True
    started = np.isin(np.arange(10), [0, 1, 2, 3, 4]); g = made_up_game(X, started, np.ones(10, bool)); F_, R, P = History(listings()).before(1, 2025, g.members)
    r = Row(g.game_id, 1, 2, 2025, g.date, g.members, g.available, F_, R, P, g.started, None); left_out = Counter(); ev = E.game_events(r, g, CONSTANTS, left_out)
    assert [e.came_in.tolist() for e in ev] == [[True, False, False, False, False], [False, True, True, False], [True, False, False]]
    assert left_out == Counter({"a period begins": 1})
    np.testing.assert_allclose(ev[1].x, E.inputs(E.counted(F_, R, P, CONSTANTS), [2, 3], [0, 4, 6], [5, 7, 8, 9]))
    assert E.game_events(r, made_up_game(X, np.isin(np.arange(10), [0, 1, 2, 3]), np.ones(10, bool))) == []            # not five starters
    X2 = X.copy(); X2[1000:, 9] = True; X2[1000:, 5] = False                                       # 9 comes in for 4, and was not available
    left_out = Counter(); assert len(E.game_events(r, made_up_game(X2, started, np.arange(10) != 9), CONSTANTS, left_out)) == 2
    assert left_out == Counter({"a period begins": 1, "a starter or an unavailable player came in": 1})


def test_the_law_by_hand(walked):
    r = walked[0][-1]; c = E.counted(r.feats, r.roles, r.pairs, OWN); law = E.Entry(np.random.default_rng(1).normal(size=len(E.NAMES)), dict(OWN))
    bench = [5, 6, 7, 8, 9]; one = law.chances(c, [0], [1, 2, 3, 4], bench); s = law.scores(c, [0], [1, 2, 3, 4], bench)
    np.testing.assert_allclose(one, np.exp(s) / np.exp(s).sum(), rtol=1e-12)
    two = law.chances(c, [0, 1], [2, 3, 4], bench); s = law.scores(c, [0, 1], [2, 3, 4], bench); sets = list(combinations(range(5), 2))
    w = np.array([np.exp(s[a] + s[b]) for a, b in sets]); want = [sum(w[q] for q, ab in enumerate(sets) if j in ab) / w.sum() for j in range(5)]
    np.testing.assert_allclose(two, want, rtol=1e-12); assert abs(two.sum() - 2) < 1e-12


def events(rng, n=300):
    out = []
    for q in range(n):
        b = int(rng.integers(3, 8)); k = int(rng.integers(1, 3)); x = rng.normal(size=(b, len(E.NAMES))); y = np.zeros(b, bool); y[rng.choice(b, k, replace=False)] = True
        out.append(E.Event(f"g{q}", 1, 2024, x, y))
    return out


def test_the_gradient_and_the_fit():
    rng = np.random.default_rng(2); ev = events(rng); G = E._groups(ev); w = rng.normal(size=len(E.NAMES)) * 0.3
    f, g = E._objective(w, G, len(ev), E.RIDGE); h = 1e-6
    num = [(E._objective(w + h * e, G, len(ev), E.RIDGE)[0] - E._objective(w - h * e, G, len(ev), E.RIDGE)[0]) / (2 * h) for e in np.eye(len(w))]
    np.testing.assert_allclose(g, num, rtol=1e-5, atol=1e-8)
    law = E.fit(ev); assert law.report["converged"] and np.abs(E._objective(law.weights, G, len(ev), E.RIDGE)[1]).max() < 1e-5
    s = E.score(law, ev); assert abs(s["loss"].mean() + 0.5 * E.RIDGE * law.weights @ law.weights - law.report["mean_loss"]) < 1e-9
    base = E.score(E.counted_law(), ev); fill = np.array([e.x[e.came_in, 0].sum() - np.log(sum(np.exp(e.x[list(c), 0].sum()) for c in combinations(range(len(e.came_in)), int(e.came_in.sum()))))
                                                          for e in ev])
    np.testing.assert_allclose(base["loss"], -fill, rtol=1e-10)


def test_save_and_load(tmp_path):
    law = E.Entry(np.arange(len(E.NAMES)) / 7.0, dict(OWN), True, dict(n_events=3)); law.save(tmp_path / "entry.json"); back = E.Entry.load(tmp_path / "entry.json")
    np.testing.assert_array_equal(back.weights, law.weights); assert back.constants == OWN and back.dnp_reason_out and back.report == dict(n_events=3)
    d = json.loads((tmp_path / "entry.json").read_text()); d["weights"] = {("x" if n == "near" else n): v for n, v in d["weights"].items()}
    (tmp_path / "renamed.json").write_text(json.dumps(d))
    with pytest.raises(ValueError, match="not this code's"):
        E.Entry.load(tmp_path / "renamed.json")
    d = json.loads((tmp_path / "entry.json").read_text()); d["constants"]["game_seconds"] = 2000; (tmp_path / "other.json").write_text(json.dumps(d))
    with pytest.raises(ValueError, match="game_seconds"):
        E.Entry.load(tmp_path / "other.json")


def test_the_table_and_what_a_reader_makes_of_it(walked):
    """The chances add up to one, and the table's own columns give them back, as a reader would compute them."""
    rows, h = walked; nxt = next_rows(h, rows); rng = np.random.default_rng(3); chart = some_chart(rng); law = E.Entry(rng.normal(size=len(E.NAMES)), dict(CONSTANTS))
    t = entries_table(law, chart, nxt); check({"entries": t}); r = nxt[0]; m = len(r.members)
    assert len(t) == sum(len(x.members) * (len(x.members) - 1) for x in nxt) and set(t.columns) >= set(E.NAMES) | {"p_enter", "leave_score", "stay_score", "own_score"}
    d = t[t.team_id == r.team_id].set_index(["out_person_id", "in_person_id"]); five = set(d.index[d.out_starts].get_level_values(0))
    assert len(five) == 5 and five == set(d.index[d.in_starts].get_level_values(1))
    bench = [p for p in r.members[r.available] if p not in five]
    for a in five:
        s = np.array([d.loc[(a, j), "leave_score"] + sum(d.loc[(c, j), "stay_score"] for c in five - {a}) + d.loc[(a, j), "own_score"] for j in bench])
        np.testing.assert_allclose(d.loc[[(a, j) for j in bench], "p_enter"], np.exp(s - s.max()) / np.exp(s - s.max()).sum(), rtol=1e-10)
    assert d.p_enter[~d.out_starts | d.in_starts].isna().all() and m == len(r.members)
    np.testing.assert_allclose(d[E.NAMES].to_numpy() @ law.weights, d.leave_score + d.stay_score + d.own_score, rtol=1e-10)


def test_the_in_game_tables_and_what_a_reader_makes_of_them(walked):
    """Every ordered pair and every player of each game's available players, the counted columns by their definitions, and the law's
    scores when two of a five leave, given back from the two tables alone."""
    rows, _ = walked; law = E.Entry(np.random.default_rng(4).normal(size=len(E.NAMES)), dict(CONSTANTS)); rep, own = in_game_tables(law, rows)
    check({"history_replacements": rep, "history_own": own}); n = [int(r.available.sum()) for r in rows]
    assert len(rep) == sum(k * (k - 1) for k in n) and len(own) == sum(n)
    assert (rep.dtypes[IN_GAME] == "float32").all() and rep.leave_score.dtype == rep.stay_score.dtype == own.own_score.dtype == "float64"
    r = next(x for x in reversed(rows) if x.available.sum() >= 8); a = np.flatnonzero(r.available); M = r.members
    d = rep[(rep.game_id == r.game_id) & (rep.team_id == r.team_id)].set_index(["out_person_id", "in_person_id"])
    o = own[(own.game_id == r.game_id) & (own.team_id == r.team_id)].set_index("person_id").own_score
    i, j = (x.ravel() for x in np.meshgrid(a, a, indexing="ij")); k = i != j; i, j = i[k], j[k]; got = d.loc[list(zip(M[i], M[j]))]
    rt = rates(r.pairs, r.roles, CONSTANTS); apart, edge = _apart_edge(r.pairs, rt, CONSTANTS)
    for name, v in (("fill", rt["fill"]), ("plays_more", rt["plays_more"]), ("apart", apart), ("depth_edge_directed", edge),
                    ("fills", r.pairs[..., PAIR_STATS.index("fills")]), ("openings", r.pairs[..., PAIR_STATS.index("openings")])):
        np.testing.assert_array_equal(got[name].to_numpy(), v[i, j].astype(np.float32))
    out, stay, bench = a[:2], a[2:5], a[5:]; want = law.scores(E.counted(r.feats, r.roles, r.pairs, CONSTANTS), out, stay, bench)
    s = [sum(d.leave_score[(M[x], M[b])] for x in out) + sum(d.stay_score[(M[x], M[b])] for x in stay) + o[M[b]] for b in bench]
    np.testing.assert_allclose(s, want, rtol=1e-12, atol=1e-12)

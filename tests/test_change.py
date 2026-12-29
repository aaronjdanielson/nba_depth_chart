"""The every-change law: fouls and the score from play-by-play, its events and inputs by hand, its law, its fit, its weights on disk.
No hub."""
import json
from collections import Counter
from itertools import combinations

import numpy as np
import pandas as pd
import pytest

from nba_depth_chart import change as K, entry as E
from nba_depth_chart.games import PERIOD_S, T_REG
from nba_depth_chart.history import FEATURES, History, Row
from nba_depth_chart.replacement import CONSTANTS
from test_chart import OWN, listings
from test_entry import made_up_game, walked  # noqa: F401  (walked is a fixture)


def test_the_second_of_a_clock_reading():
    assert K.second(1, "PT12M00.00S") == 0 and K.second(2, "PT10M43.00S") == PERIOD_S + 77 and K.second(4, "PT00M00.40S") == T_REG - 1


def test_personal_fouls_from_play_by_play():
    a = pd.DataFrame([dict(GAME_ID="g", period=1, clock="PT11M00.00S", teamId=1, personId=10, playerName="Bé", actionType="Foul", subType="Personal", description="Bé P.FOUL"),
                      dict(GAME_ID="g", period=1, clock="PT10M00.00S", teamId=1, personId=10, playerName="Bé", actionType="Foul", subType="Technical", description="T.FOUL"),
                      dict(GAME_ID="g", period=2, clock="PT11M30.00S", teamId=1, personId=10, playerName="Bé", actionType="Foul", subType="Double Personal",
                           description="Double Personal - Be (2 PF), Cole (1 PF)"),
                      dict(GAME_ID="g", period=2, clock="PT05M00.00S", teamId=2, personId=20, playerName="Cole", actionType="Foul", subType="Delay Technical", description="Delay"),
                      dict(GAME_ID="g", period=3, clock="PT06M00.00S", teamId=2, personId=21, playerName="Cole", actionType="Ejection", subType="", description="Ejection"),
                      dict(GAME_ID="g", period=3, clock="PT06M00.00S", teamId=1, personId=0, playerName="", actionType="Foul", subType="Personal", description="team")])
    fouls, ejected = K.fouls(a)
    # the double personal names "Cole", and two players of team 2 are Cole: no second foul is given
    assert {k: v.tolist() for k, v in fouls.items()} == {("g", 1, 10): [60, PERIOD_S + 30]} and ejected == {("g", 2, 21): 2 * PERIOD_S + 360}
    b = a.copy(); b.loc[4, "playerName"] = "Diaz"
    assert {k: v.tolist() for k, v in K.fouls(b)[0].items()} == {("g", 1, 10): [60, PERIOD_S + 30], ("g", 2, 20): [PERIOD_S + 30]}


def test_the_score_from_play_by_play():
    a = pd.DataFrame([dict(GAME_ID="g", actionNumber=1, period=1, clock="PT12M00.00S", teamId=0, location="", scoreHome=0, scoreAway=0),
                      dict(GAME_ID="g", actionNumber=4, period=1, clock="PT11M00.00S", teamId=7, location="v", scoreHome=0, scoreAway=2),
                      dict(GAME_ID="g", actionNumber=3, period=1, clock="PT11M30.00S", teamId=8, location="h", scoreHome=None, scoreAway=None),
                      dict(GAME_ID="g", actionNumber=6, period=2, clock="PT12M00.00S", teamId=8, location="h", scoreHome=3, scoreAway=2),
                      dict(GAME_ID="g", actionNumber=5, period=1, clock="PT11M00.00S", teamId=8, location="h", scoreHome=1, scoreAway=2),
                      dict(GAME_ID="x", actionNumber=1, period=1, clock="PT11M00.00S", teamId=0, location="", scoreHome=2, scoreAway=0)])
    a[["scoreHome", "scoreAway"]] = a[["scoreHome", "scoreAway"]].astype("Int64")
    table = K.margins(a)                            # game x has no action marked "h": no home team, no table
    assert list(table) == ["g"] and table["g"][0] == 8 and table["g"][1].tolist() == [0, 60, 60, PERIOD_S] and table["g"][2].tolist() == [0, -2, -1, 1]
    # a score at the change's own second is not used: it may follow the change
    assert [K.margin(table, "g", 8, t) for t in (0, 60, 61, PERIOD_S, PERIOD_S + 1)] == [0, 0, -1, -1, 1] and K.margin(table, "g", 7, 61) == 1
    with pytest.raises(KeyError, match="no score"):
        K.margin(table, "x", 8, 100)


def test_the_score_inputs():
    st, ml = np.array([1, 0, 1]), np.array([0.6, 0.2, 0.7])
    for m, t in ((0, 100), (-12, 1440), (40, 2500), (6, 2160), (-5, 2159), (7, 2800)):
        g, late = min(abs(m), 30) / 10, t / T_REG; close = float(t >= 2160 and abs(m) <= 6)
        np.testing.assert_allclose(K.margin_inputs(st, ml, m, t), np.stack([st * g, st * g * late, ml * g * late, st * close], axis=1), rtol=1e-12)
    assert K.margin_inputs(st, ml, -6, 2160)[:, 3].tolist() == [1, 0, 1] and K.margin_inputs(st, ml, 7, 2800)[:, 3].tolist() == [0, 0, 0]


def by_hand():
    """A made-up game: its changes, fouls and the events made of them."""
    changes = {100: ({0}, {5}),                     # a starter's first exit
               200: ({5}, {0}),                     # 0 comes back for the player who replaced it: bench only leave
               PERIOD_S: ({1}, {6}),                # a period begins (and 1 leaves for the first time)
               800: ({2, 6}, {7, 8}),               # a starter (first exit) and a reserve leave together
               900: ({7}, {9}),                     # bench only; 6 has fouled out and is off the bench
               1000: ({9}, {6})}                    # 6, disqualified, comes in: left out
    X = np.zeros((T_REG, 10), bool); on = {0, 1, 2, 3, 4}
    for t in range(T_REG):
        if t in changes:
            gone, came = changes[t]; on = (on - gone) | came
        X[t, sorted(on)] = True
    started = np.isin(np.arange(10), [0, 1, 2, 3, 4]); g = made_up_game(X, started, np.ones(10, bool)); F_, R, P = History(listings()).before(1, 2025, g.members)
    r = Row(g.game_id, 1, 2, 2025, g.date, g.members, g.available, F_, R, P, g.started, None)
    fouls = {(g.game_id, 1, 102): np.array([100, 200, 300, 400, 500]), (g.game_id, 1, 105): np.array([150, 180]), (g.game_id, 1, 106): np.arange(790, 796)}
    # team 1 is the visitor: scores at seconds 50, 800 and 850, the home team's lead 3, -10 and -12
    scores = {g.game_id: (2, np.array([50, 800, 850]), np.array([3, -10, -12]))}
    left_out = Counter(); ev = K.game_events(r, g, CONSTANTS, fouls, {}, scores, left_out)
    return r, g, ev, left_out


def test_events_by_hand():
    r, g, ev, left_out = by_hand()
    assert [e.t for e in ev] == [100, 200, PERIOD_S, 800, 900] and left_out == Counter({"a disqualified player came in": 1})
    assert [(e.bench - 100).tolist() for e in ev] == [[5, 6, 7, 8, 9], [0, 6, 7, 8, 9], [5, 6, 7, 8, 9], [1, 5, 7, 8, 9], [1, 2, 5, 9]]
    assert [e.came_in.tolist() for e in ev] == [[True, False, False, False, False], [True, False, False, False, False], [False, True, False, False, False],
                                                [False, False, True, True, False], [False, False, False, True]]
    assert [e.regimes.tolist() for e in ev] == [[True, False, False, False], [False, False, True, False], [False, True, False, False],
                                                [True, False, False, True], [False, False, True, False]]
    assert [e.who_left for e in ev] == ["starters, a first exit", "bench only", "period start", "both", "bench only"]
    assert [(e.starters_left, e.starters_in, e.k) for e in ev] == [(1, 0, 1), (0, 1, 1), (1, 0, 1), (1, 0, 2), (0, 0, 1)]
    c = E.counted(r.feats, r.roles, r.pairs, CONSTANTS); np.testing.assert_allclose(ev[3].base[:, :len(E.NAMES)], E.inputs(c, [2, 6], [0, 3, 4], [1, 5, 7, 8, 9]), rtol=1e-6)
    assert [e.margin for e in ev] == [-3, -3, -3, -3, 12]
    # the pair inputs among the bench: the stay inputs between them, the same both ways, nothing on the diagonal
    b = [1, 5, 7, 8, 9]; want = c.stay[np.ix_(b, b)].copy(); want[range(5), range(5)] = 0
    np.testing.assert_allclose(ev[3].pairs, want, rtol=1e-6); np.testing.assert_array_equal(ev[3].pairs, ev[3].pairs.swapaxes(0, 1))
    assert all(e.pairs.shape == (len(e.bench), len(e.bench), len(K.TOGETHER)) for e in ev) and ev[3].pairs.any()
    assert ev[1].base[0, K.BASE.index("swap_back")] == 1 and ev[1].base[1:, K.BASE.index("swap_back")].tolist() == [0, 0, 0, 0]


def test_the_game_and_foul_inputs_by_hand():
    """At second 900 the bench is 1, 2, 5, 9 (6 has six fouls): each input against its definition."""
    r, g, ev, _ = by_hand(); e = ev[4]; ms = r.feats[:, FEATURES.index("minutes_short")]; L = np.log1p(T_REG)
    played_s = {1: PERIOD_S, 2: 800, 5: 100, 9: 0}; last_out = {1: PERIOD_S, 2: 800, 5: 200}; nf = {1: 0, 2: 5, 5: 2, 9: 0}
    for q, j in enumerate([1, 2, 5, 9]):
        st = float(j < 5); pl = float(played_s[j] > 0)
        want = dict(started=st, played=pl, log_rest=np.log1p(900 - last_out[j]) / L if pl else 0.0, budget_left=(ms[j] * 60 - played_s[j]) / T_REG,
                    swap_back=float(j == 2), late_starter=st * 900 / T_REG, ps_started=0.0, ps_played=0.0,
                    fouls6=nf[j] / 6, foul_trouble=max(0, nf[j] - 2), five_fouls=float(nf[j] >= 5),
                    gap_started=st * 1.2, gap_late_started=st * 1.2 * 900 / T_REG, gap_late_minutes=e.base[q, K.BASE.index("minutes_long_48")] * 1.2 * 900 / T_REG,
                    close_q4_started=0.0)
        np.testing.assert_allclose([e.base[q, K.BASE.index(n)] for n in want], list(want.values()), rtol=1e-6, atol=1e-7)
    p = ev[2]; assert p.base[:, K.BASE.index("ps_played")].tolist() == [1, 0, 0, 0, 0] and p.base[:, K.BASE.index("ps_started")].tolist() == [0] * 5


def pair_inputs(rng, n):
    P = rng.normal(size=(n, n, len(K.TOGETHER))); P = P + P.swapaxes(0, 1); P[range(n), range(n)] = 0
    return P


def test_the_law_by_hand():
    rng = np.random.default_rng(1); law = K.Change(rng.normal(size=len(K.NAMES)), dict(OWN)); base = rng.normal(size=(5, len(K.BASE))); regimes = [True, False, False, True]
    base[:, K._ST] = [1, 0, 1, 0, 0]                                     # two of the bench started the game
    assert len(K.NAMES) == 5 * (len(K.BASE) + len(K.TOGETHER)) + len(K.BASE) and K.NAMES[K._NP:K._NP + 4] == K.TOGETHER
    assert K.NAMES[K._NQ - 1] == "both:together:guards" and K.NAMES[K._NQ:] == ["starter:" + n for n in K.BASE] and K.NAMES[-1] == "starter:close_q4_started"
    W = law.weights[:K._NP].reshape(5, len(K.BASE)); w = W[0] + W[1] + W[4]; np.testing.assert_allclose(law.effective(regimes), w, rtol=1e-12)
    V = law.weights[K._NP:K._NQ].reshape(5, len(K.TOGETHER)); v = V[0] + V[1] + V[4]; np.testing.assert_allclose(law.effective_pairs(regimes), v, rtol=1e-12)
    u = law.weights[K._NQ:]; s = np.array([x @ (w + u) if x[K._ST] else x @ w for x in base]); P = pair_inputs(rng, 5)
    np.testing.assert_allclose(law.scores(base, regimes), s, rtol=1e-12)
    for k in (1, 2, 3):
        sets = list(combinations(range(5), k)); e = np.array([np.exp(sum(s[a] for a in I) + sum(P[a, b] @ v for a, b in combinations(I, 2))) for I in sets])
        want = [sum(e[q] for q, I in enumerate(sets) if j in I) / e.sum() for j in range(5)]
        p = law.chances(base, regimes, k, P); np.testing.assert_allclose(p, want, rtol=1e-12); assert abs(p.sum() - k) < 1e-12
        Z, ps = law.set_chances(base, regimes, k, P); np.testing.assert_allclose(ps, e / e.sum(), rtol=1e-12)
    # without pair inputs, no pair terms
    sets = list(combinations(range(5), 2)); e = np.array([np.exp(s[a] + s[b]) for a, b in sets])
    np.testing.assert_allclose(law.chances(base, regimes, 2), [sum(e[q] for q, ab in enumerate(sets) if j in ab) / e.sum() for j in range(5)], rtol=1e-12)
    ev = K.Event("g", 1, 2025, 5, np.arange(5), base.astype(np.float32), np.array([0, 1, 1, 0, 0], bool), np.array(regimes), 1, 0, 2)
    np.testing.assert_allclose(ev.x() @ K._players(law.weights), s, rtol=1e-5)


def test_the_pairs_of_each_set():
    rng = np.random.default_rng(4); P = pair_inputs(rng, 6); Z = E.subsets(6, 3)
    want = [sum(P[a, b] for a, b in combinations(np.flatnonzero(z), 2)) for z in Z]
    np.testing.assert_allclose(K.together(Z, P), want, rtol=1e-12); np.testing.assert_allclose(K.together(Z, np.stack([P, 2 * P]))[1], 2 * np.array(want), rtol=1e-12)


def events(rng, n=300):
    out = []
    for q in range(n):
        b = int(rng.integers(3, 8)); k = int(rng.integers(1, 3)); y = np.zeros(b, bool); y[rng.choice(b, k, replace=False)] = True
        out.append(K.Event(f"g{q}", 1, 2024, 5, np.arange(b), rng.normal(size=(b, len(K.BASE))).astype(np.float32), y, rng.random(4) < 0.3, 1, 0, k, 0,
                           pair_inputs(rng, b).astype(np.float32)))
    return out


def test_the_gradient_and_the_fit():
    rng = np.random.default_rng(2); ev = events(rng); G = [g[:5] for g in K._groups(ev)]; ridge = K.ridge_vector(); w = rng.normal(size=len(K.NAMES)) * 0.1
    assert ridge[K.NAMES.index("together:lift")] == K.RIDGE[0] and ridge[K.NAMES.index("ps:together:lift")] == K.RIDGE[1] and ridge[K.NAMES.index("ps:lift")] == K.RIDGE[1]
    assert ridge[K.NAMES.index("starter:lift")] == K.RIDGE[1] and ridge[K.NAMES.index("lift")] == K.RIDGE[0]
    f, g = K._objective(w, G, len(ev), ridge); h = 1e-6
    num = [(K._objective(w + h * e, G, len(ev), ridge)[0] - K._objective(w - h * e, G, len(ev), ridge)[0]) / (2 * h) for e in np.eye(len(w))]
    np.testing.assert_allclose(g, num, rtol=1e-4, atol=1e-7)
    # with no pair weights and no starter copy, the entry law's objective (sets scored by their players alone)
    w0 = np.r_[w[:K._NP], np.zeros(len(K.NAMES) - K._NP)]; f0, g0 = K._objective(w0, G, len(ev), ridge)
    fe, ge = E._objective(w0[:K._NP], [(Z, X[..., :K._NP], y) for Z, X, _, _, y in G], len(ev), ridge[:K._NP]); assert abs(f0 - fe) < 1e-12
    np.testing.assert_allclose(g0[:K._NP], ge, rtol=1e-10, atol=1e-14)
    law = K.fit(ev); assert law.report["converged"] and np.abs(K._objective(law.weights, G, len(ev), ridge)[1]).max() < 5e-5     # 188 weights, made-up events
    s = K.score(law, ev); assert abs(s["loss"].mean() + 0.5 * law.weights @ (ridge * law.weights) - law.report["mean_loss"]) < 1e-6
    for e, x in zip(ev[:40], s["loss"][:40]):                  # the loss is that of the set that came in, pairs counted
        Z, p = law.set_chances(e.base, e.regimes, e.k, e.pairs); assert abs(-np.log(p[(Z == e.came_in).all(1)][0]) - x) < 1e-4


def test_save_and_load(tmp_path):
    law = K.Change(np.arange(len(K.NAMES)) / 7.0, dict(OWN), True, dict(n_events=3)); law.save(tmp_path / "change.json"); back = K.Change.load(tmp_path / "change.json")
    np.testing.assert_array_equal(back.weights, law.weights); assert back.constants == OWN and back.dnp_reason_out and back.report == dict(n_events=3)
    for old in ("both:fouls6", "together:bigs", "first:together:lift", "starter:lift", "starter:close_q4_started"):
        d = json.loads((tmp_path / "change.json").read_text()); d["weights"] = {("x" if n == old else n): v for n, v in d["weights"].items()}
        (tmp_path / "renamed.json").write_text(json.dumps(d))
        with pytest.raises(ValueError, match="not this code's"):
            K.Change.load(tmp_path / "renamed.json")


def test_a_version_fitted_before_the_pair_inputs(tmp_path):
    """Its names are this code's but the pairs': it loads with zero weight on them, its chances unchanged."""
    rng = np.random.default_rng(5); names = K.NAMES[:K._NP]; w = rng.normal(size=len(names))
    (tmp_path / "old.json").write_text(json.dumps(dict(weights=dict(zip(names, w.tolist())), constants=dict(OWN, dnp_reason_out=True))))
    law = K.Change.load(tmp_path / "old.json"); np.testing.assert_array_equal(law.weights[:K._NP], w); assert not law.weights[K._NP:].any()
    base = rng.normal(size=(6, len(K.BASE))); P = pair_inputs(rng, 6)
    np.testing.assert_allclose(law.chances(base, [False, True, False, False], 3, P), law.chances(base, [False, True, False, False], 3), rtol=1e-12)
    # the pairs' names out of order: refused
    d = dict(zip(names + K.NAMES[K._NP:][::-1], np.zeros(len(K.NAMES)).tolist()))
    (tmp_path / "bad.json").write_text(json.dumps(dict(weights=d, constants=dict(OWN, dnp_reason_out=True))))
    with pytest.raises(ValueError, match="not this code's"):
        K.Change.load(tmp_path / "bad.json")


def test_a_version_fitted_before_the_score_inputs(tmp_path):
    """Its names are a leading part of BASE, each with its copies: it loads with zero weight on the score inputs, its chances unchanged."""
    old = K.BASE[:len(K.BASE) - len(K.MARGIN)]; names = old + [f"{r}:{n}" for r in K.REGIMES for n in old]
    rng = np.random.default_rng(3); w = rng.normal(size=len(names))
    (tmp_path / "old.json").write_text(json.dumps(dict(weights=dict(zip(names, w.tolist())), constants=dict(OWN, dnp_reason_out=True))))
    law = K.Change.load(tmp_path / "old.json"); W = law.weights[:K._NP].reshape(1 + len(K.REGIMES), len(K.BASE)); assert not law.weights[K._NP:].any()
    np.testing.assert_array_equal(W[:, :len(old)].ravel(), w); assert not W[:, len(old):].any()
    base = rng.normal(size=(6, len(K.BASE))); regimes = [False, False, True, False]
    s = base[:, :len(old)] @ (np.r_[1.0, np.asarray(regimes, float)] @ w.reshape(1 + len(K.REGIMES), len(old)))
    sets = list(combinations(range(6), 2)); e = np.array([np.exp(s[a] + s[b]) for a, b in sets])
    np.testing.assert_allclose(law.chances(base, regimes, 2), [sum(e[q] for q, ab in enumerate(sets) if j in ab) / e.sum() for j in range(6)], rtol=1e-10)
    # not a leading part (an input left out from the middle), or copies out of order: refused
    for bad in (old[:5] + old[6:], None):
        n2 = (bad + [f"{r}:{n}" for r in K.REGIMES for n in bad]) if bad else old + [f"{r}:{n}" for r in reversed(K.REGIMES) for n in old]
        (tmp_path / "bad.json").write_text(json.dumps(dict(weights={n: 0.0 for n in n2}, constants=dict(OWN, dnp_reason_out=True))))
        with pytest.raises(ValueError, match="not this code's"):
            K.Change.load(tmp_path / "bad.json")


def test_a_version_fitted_before_the_starter_copy(tmp_path):
    """Its names are this code's up to the starters' copy: it loads with zero weight on the copy, its chances unchanged; a starter copy
    without the pair inputs is refused."""
    rng = np.random.default_rng(6); names = K.NAMES[:K._NQ]; w = rng.normal(size=len(names))
    (tmp_path / "old.json").write_text(json.dumps(dict(weights=dict(zip(names, w.tolist())), constants=dict(OWN, dnp_reason_out=True))))
    law = K.Change.load(tmp_path / "old.json"); np.testing.assert_array_equal(law.weights[:K._NQ], w); assert not law.weights[K._NQ:].any()
    base = rng.normal(size=(6, len(K.BASE))); base[:, K._ST] = [1, 1, 0, 0, 1, 0]; P = pair_inputs(rng, 6); regimes = [False, False, True, False]
    np.testing.assert_allclose(law.scores(base, regimes), base @ law.effective(regimes), rtol=1e-12)
    full = K.Change(np.r_[w, rng.normal(size=len(K.STARTER))], dict(OWN)); assert not np.allclose(full.chances(base, regimes, 2, P), law.chances(base, regimes, 2, P))
    d = dict(zip(K.NAMES[:K._NP] + K.STARTER, np.zeros(K._NP + len(K.STARTER)).tolist()))
    (tmp_path / "bad.json").write_text(json.dumps(dict(weights=d, constants=dict(OWN, dnp_reason_out=True))))
    with pytest.raises(ValueError, match="not this code's.*a starter copy without the pair inputs"):
        K.Change.load(tmp_path / "bad.json")


def test_the_build_tables_by_block_give_the_law_back(walked):
    """The every-change law's columns of history_replacements and history_own, summed over the blocks that hold at a change, give
    the part of s_j from the entry law's inputs and the pair term of two who come in together; entries carries the same scores."""
    from test_chart import some_chart
    from nba_depth_chart.tables import change_columns, check, entries_table, in_game_tables, next_rows
    rows, h = walked; rng = np.random.default_rng(7); law = K.Change(rng.normal(size=len(K.NAMES)), dict(CONSTANTS))
    entry = E.Entry(rng.normal(size=len(E.NAMES)), dict(CONSTANTS)); rep, own = in_game_tables(entry, rows, law)
    check({"history_replacements": rep, "history_own": own}); pair_cols, own_cols = change_columns()
    assert set(pair_cols) <= set(rep.columns) and set(own_cols) <= set(own.columns) and (rep.dtypes[pair_cols] == "float64").all()
    plain, _ = in_game_tables(entry, rows); np.testing.assert_array_equal(rep[plain.columns].to_numpy(), plain.to_numpy())
    r = next(x for x in reversed(rows) if x.available.sum() >= 8); a = np.flatnonzero(r.available); M = r.members
    d = rep[(rep.game_id == r.game_id) & (rep.team_id == r.team_id)].set_index(["out_person_id", "in_person_id"])
    o = own[(own.game_id == r.game_id) & (own.team_id == r.team_id)].set_index("person_id")
    c = E.counted(r.feats, r.roles, r.pairs, CONSTANTS); out, stay, bench = a[:2], a[2:5], a[5:]; regimes = [True, False, True, False]
    W, _ = law.blocks(); U = W[-1]; on = ["shared"] + [g for g, x in zip(K.REGIMES, regimes) if x]
    for q, b in enumerate(bench):
        started = q == 0; blocks = on + (["starter"] if started else [])
        w = law.effective(regimes)[:len(E.NAMES)] + started * U
        want = E.Entry(w, dict(CONSTANTS)).scores(c, out, stay, [b])[0]
        got = sum(d.loc[(M[x], M[b]), f"leave_score_{k}"] for x in out for k in blocks) + sum(d.loc[(M[x], M[b]), f"stay_score_{k}"] for x in stay for k in blocks)
        got += sum(o.loc[M[b], f"own_score_{k}"] for k in blocks)
        np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-12)
    x, y = bench[:2]; got = sum(d.loc[(M[x], M[y]), f"together_score_{k}"] for k in on)
    np.testing.assert_allclose(got, c.stay[y, x] @ law.effective_pairs(regimes), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(o.loc[M[a], "minutes_short"], r.feats[a, FEATURES.index("minutes_short")])
    np.testing.assert_allclose(o.loc[M[a], "minutes_long_48"], r.feats[a, FEATURES.index("minutes_long")] / 48)
    nxt = next_rows(h, rows); chart = some_chart(rng); t = entries_table(entry, chart, nxt, law); check({"entries": t})
    for k, b in enumerate(K.BLOCKS):
        t1 = entries_table(E.Entry(W[k], dict(CONSTANTS)), chart, nxt)
        for part in ("leave", "stay", "own"):
            np.testing.assert_allclose(t[f"{part}_score_{b}"], t1[f"{part}_score"], rtol=1e-12, atol=1e-12)


def test_the_unlisted_table_is_what_the_walk_gives_a_new_player(walked):
    """A player new to the league added to a team's list: his own inputs, and those of every pair he is in, are the table's rows for
    the two position steps."""
    from nba_depth_chart.tables import check, next_rows, unlisted_table
    rows, h = walked; rng = np.random.default_rng(9); law = K.Change(rng.normal(size=len(K.NAMES)), dict(CONSTANTS))
    entry = E.Entry(rng.normal(size=len(E.NAMES)), dict(CONSTANTS)); u = unlisted_table(entry, law, h); check({"entries_unlisted": u})
    assert len(u) == 25; u = u.set_index(["out_step", "in_step"])
    r = next_rows(h, rows)[0]; new = 10 ** 9; members = np.r_[r.members, new]
    F, R, P = h.before(r.team_id, r.season, members); c = E.counted(F, R, P, CONSTANTS); m = len(members) - 1
    step = lambda k: int(np.argmax(R[k, :5]))                                                                   # noqa: E731
    np.testing.assert_allclose(u[list(E.OWN)].to_numpy(), np.tile(c.own[m], (25, 1)), rtol=1e-12)
    for k in range(m):
        np.testing.assert_allclose(u.loc[(step(k), step(m)), list(E.LEAVE) + list(E.STAY)].to_numpy(float), np.r_[c.leave[k, m], c.stay[m, k]], rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(u.loc[(step(m), step(k)), list(E.LEAVE)].to_numpy(float), c.leave[m, k], rtol=1e-12, atol=1e-12)

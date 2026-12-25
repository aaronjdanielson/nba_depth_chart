"""The every-change law: fouls from play-by-play, its events and inputs by hand, its law, its fit, its weights on disk. No hub."""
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
from test_entry import made_up_game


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
    left_out = Counter(); ev = K.game_events(r, g, CONSTANTS, fouls, {}, left_out)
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
    assert ev[1].base[0, K.BASE.index("swap_back")] == 1 and ev[1].base[1:, K.BASE.index("swap_back")].tolist() == [0, 0, 0, 0]


def test_the_game_and_foul_inputs_by_hand():
    """At second 900 the bench is 1, 2, 5, 9 (6 has six fouls): each input against its definition."""
    r, g, ev, _ = by_hand(); e = ev[4]; ms = r.feats[:, FEATURES.index("minutes_short")]; L = np.log1p(T_REG)
    played_s = {1: PERIOD_S, 2: 800, 5: 100, 9: 0}; last_out = {1: PERIOD_S, 2: 800, 5: 200}; nf = {1: 0, 2: 5, 5: 2, 9: 0}
    for q, j in enumerate([1, 2, 5, 9]):
        st = float(j < 5); pl = float(played_s[j] > 0)
        want = dict(started=st, played=pl, log_rest=np.log1p(900 - last_out[j]) / L if pl else 0.0, budget_left=(ms[j] * 60 - played_s[j]) / T_REG,
                    swap_back=float(j == 2), late_starter=st * 900 / T_REG, ps_started=0.0, ps_played=0.0,
                    fouls6=nf[j] / 6, foul_trouble=max(0, nf[j] - 2), five_fouls=float(nf[j] >= 5))
        np.testing.assert_allclose([e.base[q, K.BASE.index(n)] for n in want], list(want.values()), rtol=1e-6, atol=1e-7)
    p = ev[2]; assert p.base[:, K.BASE.index("ps_played")].tolist() == [1, 0, 0, 0, 0] and p.base[:, K.BASE.index("ps_started")].tolist() == [0] * 5


def test_the_law_by_hand():
    rng = np.random.default_rng(1); law = K.Change(rng.normal(size=len(K.NAMES)), dict(OWN)); base = rng.normal(size=(5, len(K.BASE))); regimes = [True, False, False, True]
    W = law.weights.reshape(5, len(K.BASE)); w = W[0] + W[1] + W[4]; np.testing.assert_allclose(law.effective(regimes), w, rtol=1e-12)
    s = base @ w; sets = list(combinations(range(5), 2)); e = np.array([np.exp(s[a] + s[b]) for a, b in sets])
    want = [sum(e[q] for q, ab in enumerate(sets) if j in ab) / e.sum() for j in range(5)]
    p = law.chances(base, regimes, 2); np.testing.assert_allclose(p, want, rtol=1e-12); assert abs(p.sum() - 2) < 1e-12
    ev = K.Event("g", 1, 2025, 5, np.arange(5), base.astype(np.float32), np.array([0, 1, 1, 0, 0], bool), np.array(regimes), 1, 0, 2)
    np.testing.assert_allclose(ev.x() @ law.weights, base.astype(np.float32) @ w, rtol=1e-5)


def events(rng, n=300):
    out = []
    for q in range(n):
        b = int(rng.integers(3, 8)); k = int(rng.integers(1, 3)); y = np.zeros(b, bool); y[rng.choice(b, k, replace=False)] = True
        out.append(K.Event(f"g{q}", 1, 2024, 5, np.arange(b), rng.normal(size=(b, len(K.BASE))).astype(np.float32), y, rng.random(4) < 0.3, 1, 0, k))
    return out


def test_the_gradient_and_the_fit():
    rng = np.random.default_rng(2); ev = events(rng); G = [(Z, X, y) for Z, X, y, _ in K._groups(ev)]; ridge = K.ridge_vector(); w = rng.normal(size=len(K.NAMES)) * 0.1
    f, g = E._objective(w, G, len(ev), ridge); h = 1e-6
    num = [(E._objective(w + h * e, G, len(ev), ridge)[0] - E._objective(w - h * e, G, len(ev), ridge)[0]) / (2 * h) for e in np.eye(len(w))]
    np.testing.assert_allclose(g, num, rtol=1e-4, atol=1e-7)
    law = K.fit(ev); assert law.report["converged"] and np.abs(E._objective(law.weights, G, len(ev), ridge)[1]).max() < 1e-5
    s = K.score(law, ev); assert abs(s["loss"].mean() + 0.5 * law.weights @ (ridge * law.weights) - law.report["mean_loss"]) < 1e-6
    one = [law.chances(e.base, e.regimes, e.k) for e in ev[:20]]
    np.testing.assert_allclose([-np.log(np.prod(p[e.came_in])) for p, e in zip(one, ev[:20]) if e.k == 1], [x for x, e in zip(s["loss"][:20], ev[:20]) if e.k == 1], rtol=1e-4)


def test_save_and_load(tmp_path):
    law = K.Change(np.arange(len(K.NAMES)) / 7.0, dict(OWN), True, dict(n_events=3)); law.save(tmp_path / "change.json"); back = K.Change.load(tmp_path / "change.json")
    np.testing.assert_array_equal(back.weights, law.weights); assert back.constants == OWN and back.dnp_reason_out and back.report == dict(n_events=3)
    d = json.loads((tmp_path / "change.json").read_text()); d["weights"] = {("x" if n == "both:fouls6" else n): v for n, v in d["weights"].items()}
    (tmp_path / "renamed.json").write_text(json.dumps(d))
    with pytest.raises(ValueError, match="not this code's"):
        K.Change.load(tmp_path / "renamed.json")

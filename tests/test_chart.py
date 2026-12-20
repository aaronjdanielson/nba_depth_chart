"""Made-up games only: no hub, no network."""
from itertools import combinations

import numpy as np
import pandas as pd
import pytest

from nba_depth_chart import chart as C
from nba_depth_chart.games import T_REG, Listings, complete, court_matrix, rosters
from nba_depth_chart.history import FEATURES, PAIR_STATS, SLOW, FAST, Game, History, game_pairs, nearness, walk
from nba_depth_chart.replacement import LEAGUE_FILL, PRIOR_OPENINGS, VACANCY, rates, vacancy_inputs
from nba_depth_chart.tables import check, current_tables, history_table, next_rows

F = {f: k for k, f in enumerate(FEATURES)}; P = {p: k for k, p in enumerate(PAIR_STATS)}; POS = ["G", "G", "F", "F", "C", "G", "F", "C", "G-F", "F-C"]


def listings(teams=(1, 2)):
    ids = [100 * t + k for t in teams for k in range(10)]
    return Listings(pd.DataFrame(dict(player_id=ids, season=2024, position=POS * len(teams), height=["6-6"] * len(ids))), pd.DataFrame(columns=["player_id", "position", "height"]))


def game(n, team, opp, date, rng, out=(), start=None):
    """Ten players, five start, one random swap a minute."""
    ids = 100 * team + np.arange(10); av = ~np.isin(np.arange(10), out); on = list(start if start is not None else np.flatnonzero(av)[:5]); X = np.zeros((T_REG, 10), bool); started = np.isin(np.arange(10), on)
    for m in range(48):
        X[60 * m:60 * (m + 1), on] = True
        bench = [k for k in np.flatnonzero(av) if k not in on]; on[rng.integers(5)] = int(rng.choice(bench))
    return Game(f"00224{n:05d}", team, opp, 2025, pd.Timestamp(date), ids, av, started, X.sum(0), True, np.packbits(X, axis=0))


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
    return C.Chart(rng.normal(size=len(C.PRIORITY)), rng.normal(size=len(VACANCY)), rng.normal(size=3), rng.normal(size=3), np.array([.4, .3, 0.]))


def test_no_result_reaches_its_own_rows():
    """Changing what happened on the last date changes none of that date's rows, and no earlier ones."""
    a, b = season(np.random.default_rng(0)), season(np.random.default_rng(0))
    for g in b[-2:]:
        new = game(int(g.game_id[-5:]), g.team_id, g.opponent, g.date, np.random.default_rng(99), start=[5, 6, 7, 8, 9]); g.started, g.seconds, g.packed = new.started, new.seconds, new.packed
    for x, y in zip(walk(a, History(listings())), walk(b, History(listings()))):
        np.testing.assert_array_equal(x.feats, y.feats); np.testing.assert_array_equal(x.pairs, y.pairs)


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


def test_chart_is_the_law_by_hand(rows):
    c = some_chart(np.random.default_rng(1)); r = rows[7]; s = c.scores(r.feats, r.roles, r.pairs, r.available, np.array([.5, .2, .1])); lp, Z = c.log_probs(s, r.roles, r.available)
    assert np.exp(lp).sum() == pytest.approx(1) and (Z[:, ~r.available] == 0).all() and (Z.sum(1) == 5).all(); u = {}
    for five in combinations(np.flatnonzero(r.available), 5):
        pos = [int(r.roles[k, :5].argmax()) for k in five]; pairs = list(combinations(pos, 2))
        u[five] = s[list(five)].sum() + c.pair @ [sum(a == b for a, b in pairs), sum(a > 2 and b > 2 for a, b in pairs), sum(a < 2 and b < 2 for a, b in pairs)]
    z = np.logaddexp.reduce(list(u.values()))
    for q in (0, 17, len(Z) - 1):
        assert lp[q] == pytest.approx(u[tuple(np.flatnonzero(Z[q]))] - z)


def test_fit_recovers_a_known_gradient_zero(rows):
    """At the fitted weights no small step improves the penalised likelihood."""
    ops = C.openings(rows); c = C.fit(ops, ridge=1.0); base = C.score(c, ops)["loss"].sum() + 0.5 * sum((x ** 2).sum() for x in (c.priority, c.vacancy, c.opponent, c.pair)); rng = np.random.default_rng(0)
    for _ in range(5):
        d = C.Chart(*(x + 1e-2 * rng.normal(size=x.shape) for x in (c.priority, c.vacancy, c.opponent, c.pair)), c.opponent_mean)
        assert C.score(d, ops)["loss"].sum() + 0.5 * sum((x ** 2).sum() for x in (d.priority, d.vacancy, d.opponent, d.pair)) > base


def test_save_and_load(tmp_path, rows):
    c = some_chart(np.random.default_rng(2)); c.save(tmp_path / "chart.json"); d = C.Chart.load(tmp_path / "chart.json")
    for a in ("priority", "vacancy", "opponent", "pair", "opponent_mean"):
        np.testing.assert_array_equal(getattr(c, a), getattr(d, a))
    (tmp_path / "chart.json").write_text((tmp_path / "chart.json").read_text().replace("place_open", "other")); pytest.raises(ValueError, C.Chart.load, tmp_path / "chart.json")


def test_tables():
    h = History(listings()); rows = list(walk(season(np.random.default_rng(0)), h)); c = some_chart(np.random.default_rng(4)); t = {"history": history_table(c, rows)}
    nxt = next_rows(h, rows); t["current"], t["replacements"] = current_tables(c, nxt); check(t)
    assert len(t["history"]) == 160 and len(t["current"]) == 20 and len(t["replacements"]) == 180
    r = nxt[0]; gone = r.available.copy(); gone[3] = False; one = t["replacements"].query("team_id == 1 and out_person_id == 103").set_index("in_person_id").p_start_in_without_out
    lp, Z = c.log_probs(c.scores(r.feats, r.roles, r.pairs, gone), r.roles, gone); assert one[107] == pytest.approx(float(np.exp(lp) @ Z[:, 7])); assert one.sum() == pytest.approx(5)
    with pytest.raises(ValueError):
        check({**t, "current": pd.concat([t["current"]] * 2)})


def test_rosters_and_court():
    box = pd.DataFrame(dict(GAME_ID="g", TEAM_ID=1, PERSON_ID=[1, 2, 3, 4], POSITION=["G", "", "", ""], COMMENT=["", "DNP - Coach's Decision", "DND - Injury", ""], MIN=[30., 0, 0, 12.]))
    r = rosters(box, pd.DataFrame(dict(GAME_ID="g", TEAM_ID=1, PERSON_ID=[4, 5]))).set_index("player_id")
    assert r.available.to_dict() == {1: True, 2: True, 3: False, 4: False, 5: False} and r.starter_box.sum() == 1
    X, p = court_matrix(np.array([0, 0, 100.]), np.array([100.5, 2880, 2880.]), np.array([7, 8, 9])); assert p.tolist() == [7, 8, 9] and X.sum(0).tolist() == [101, 2880, 2780] and not complete(X, 4)


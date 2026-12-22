#!/usr/bin/env python3
"""Candidate inputs of the chart of recent play (20 December 2026), on the selection split: seasons through 2023-24 (nothing later
is read). It writes the openings with their candidate inputs to DEPTH_CHART_SCRATCH; recent_play_select.py fits and scores forms of them.

Every value describes a player before a game, from games of earlier dates only. Over each opening's available players:

behind   behind_sum: bench_j * sum over the missing starters i of edge_ij, edge_ij = apart_ij * fill_ij * plays_more_ij (j behind i);
         behind_log: bench_j * log of the mean of edge_ij over the missing; behind_any: the sum without the bench gate
back     a regular starter back from an absence; pre = starts / (n + 1) over his last (at most 10) available games before it.
         back0: tonight is his first game back; back1_bench: second game back, he did not start the first; back2_bench: third to
         sixth game back, not started since; back_bench_minutes: (back1 + back2) * minutes since return / (minutes before + 5);
         give_back: sum over those due (back1 + back2) of starts_gained_ij, what a stand-in may now lose
play     game score per 36 minutes, long (25 games) and short (5), shrunk by 60 minutes toward the league's rate; plus-minus per 48
         minutes, long and short, shrunk by 300 minutes toward zero
trust    close_rel: share of the team's close seconds (last five minutes of the fourth quarter or of overtime, within five points) he
         was on court, less his share of minutes in those games, over (close seconds + 600), 25 games; strong_slope: slope of his
         minutes share on the opponent's strength (point margin a game, 0.95 a game, / 5), 25 games; strong_x_tonight: the slope
         times tonight's opponent's strength; close_rel_short: close_rel over 5 games

Kept as the record behind the chart of recent play in docs/method.md. It is not part of the spoke: the package does not import it and
the nightly update does not run it. It was written for the package as it stood at commit f95b05a, before the chosen inputs entered it,
so run it against an export of that commit:

    git archive f95b05a nba_depth_chart | tar -x -C <folder>
    DEPTH_CHART_REPO=<folder> DEPTH_CHART_SCRATCH=<folder for the openings and fits> python <this script> ...

S2_BEFORE (default 2024-07-01) and S2_FIT_TO (default 2023) choose the split: 2025-07-01 and 2024 give the confirmation split.
"""
import os
import pickle
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

REPO = os.environ["DEPTH_CHART_REPO"]
sys.path.insert(0, REPO)
from nba_depth_chart import chart as C  # noqa: E402
from nba_depth_chart import hub  # noqa: E402
from nba_depth_chart.build import Inputs  # noqa: E402
from nba_depth_chart.games import rosters, season_of  # noqa: E402
from nba_depth_chart.history import FEATURES, PAIR_STATS  # noqa: E402
from nba_depth_chart.replacement import APART_S, rates  # noqa: E402

OUT = Path(os.environ["DEPTH_CHART_SCRATCH"])
BEFORE, FIT_TO = os.environ.get("S2_BEFORE", "2024-07-01"), int(os.environ.get("S2_FIT_TO", "2023"))   # selection split by default
F = {f: k for k, f in enumerate(FEATURES)}
P = {p: k for k, p in enumerate(PAIR_STATS)}
NAMES = ["behind_sum", "behind_log", "behind_any",
         "back0", "back1_bench", "back2_bench", "back_bench_minutes", "give_back",
         "gs36_long", "gs36_short", "pm48_long", "pm48_short",
         "close_rel", "strong_slope", "strong_x_tonight", "close_rel_short"]
DL, DS = np.exp(-1 / 25), np.exp(-1 / 5)
T0 = time.time()


def say(*a):
    print(f"[{time.time() - T0:5.0f}s]", *a, flush=True)


def player_games():
    """Every available player of every regular-season game: minutes, game score, plus-minus, close seconds, opponent strength."""
    con = sqlite3.connect(f"file:{hub.DB_DIR / 'nba.db'}?mode=ro", uri=True)
    span = ("2018-09-01", BEFORE)
    G = pd.read_sql("select GAME_ID game_id, GAME_DATE game_date, HOME_TEAM_ID home, AWAY_TEAM_ID away, HOME_PTS hp, AWAY_PTS ap from games "
                    "where GAME_ID like '002%' and GAME_DATE >= ? and GAME_DATE < ?", con, params=span)
    G["game_date"] = pd.to_datetime(G.game_date); G["season"] = G.game_id.map(season_of)
    which = "GAME_ID in (select GAME_ID from games where GAME_ID like '002%' and GAME_DATE >= ? and GAME_DATE < ?)"
    box = pd.read_sql(f"select GAME_ID, TEAM_ID, PERSON_ID, POSITION, COMMENT, MIN, PTS, FGM, FGA, FTM, FTA, OREB, DREB, AST, STL, BLK, TOV, PF, PLUS_MINUS "
                      f"from box_players where {which}", con, params=span)
    ina = pd.read_sql(f"select GAME_ID, TEAM_ID, PERSON_ID from game_inactives where {which}", con, params=span)
    ros = rosters(box, ina)
    st = box.rename(columns={"GAME_ID": "game_id", "TEAM_ID": "team_id", "PERSON_ID": "player_id"}).astype({"team_id": "int64", "player_id": "int64"})
    for c in ["MIN", "PTS", "FGM", "FGA", "FTM", "FTA", "OREB", "DREB", "AST", "STL", "BLK", "TOV", "PF", "PLUS_MINUS"]:
        st[c] = pd.to_numeric(st[c], errors="coerce").fillna(0.0)
    st["gs"] = (st.PTS + 0.4 * st.FGM - 0.7 * st.FGA - 0.4 * (st.FTA - st.FTM) + 0.7 * st.OREB + 0.3 * st.DREB + st.STL + 0.7 * st.AST + 0.7 * st.BLK
                - 0.4 * st.PF - st.TOV)
    st = st.drop_duplicates(["game_id", "team_id", "player_id"])
    pg = ros[ros.available][["game_id", "team_id", "player_id"]].merge(st[["game_id", "team_id", "player_id", "MIN", "gs", "PLUS_MINUS"]], how="left",
                                                                         on=["game_id", "team_id", "player_id"])
    pg = pg.fillna({"MIN": 0.0, "gs": 0.0, "PLUS_MINUS": 0.0}).merge(G[["game_id", "game_date", "home", "away", "season"]], on="game_id")
    pg["opp"] = np.where(pg.team_id == pg.home, pg.away, pg.home)
    # opponent strength before each game: decayed point margin a game, halved at a new season, five games of prior at zero
    tm = pd.concat([pd.DataFrame(dict(team=G.home, date=G.game_date, season=G.season, game_id=G.game_id, margin=G.hp - G.ap)),
                    pd.DataFrame(dict(team=G.away, date=G.game_date, season=G.season, game_id=G.game_id, margin=G.ap - G.hp))])
    tm = tm.sort_values(["team", "date", "game_id"]).reset_index(drop=True)
    S = W = 0.0; last = (None, None); after = np.zeros(len(tm))
    for i, (team, season, margin) in enumerate(zip(tm.team.to_numpy(), tm.season.to_numpy(), tm.margin.to_numpy(dtype=float))):
        if team != last[0]:
            S = W = 0.0
        elif season != last[1]:
            S, W = 0.5 * S, 0.5 * W
        S, W = 0.95 * S + margin, 0.95 * W + 1.0; after[i] = S / (W + 5.0); last = (team, season)
    tm["strength"] = after / 5.0
    # close seconds from the play-by-play
    parts, team_close = [], []
    for season in sorted(G.season.unique().tolist()):
        cols = ["source_game_id", "game_type", "period", "poss_start_time", "poss_end_time", "home_score_start", "away_score_start",
                "home_on_court_source_player_ids", "away_on_court_source_player_ids", "home_on_court_probs", "away_on_court_probs"]
        d = pq.read_table(hub.STANDARD / "play_by_play" / "NBA" / f"{season}.parquet", columns=cols).to_pandas()
        d = d[d.game_type == "Regular Season"].copy()
        for k in ("period", "home_score_start", "away_score_start"):
            d[k] = d[k].astype(np.int64)
        for k in ("poss_start_time", "poss_end_time"):
            d[k] = d[k].astype(np.float64)
        rem = np.where(d.period >= 5, 2880 + 300 * (d.period - 4) - d.poss_start_time, 2880 - d.poss_start_time)
        c = d[(d.period >= 4) & (rem <= 300) & ((d.home_score_start - d.away_score_start).abs() <= 5)].copy()
        c["dur"] = (c.poss_end_time - c.poss_start_time).clip(lower=0)
        team_close.append(c.groupby("source_game_id").dur.sum())
        for side in ("home", "away"):
            e = c[["source_game_id", "dur", f"{side}_on_court_source_player_ids", f"{side}_on_court_probs"]].explode([f"{side}_on_court_source_player_ids", f"{side}_on_court_probs"])
            e = e.dropna(subset=[f"{side}_on_court_source_player_ids"])
            e["sec"] = e.dur * e[f"{side}_on_court_probs"].astype(float); e["player_id"] = e[f"{side}_on_court_source_player_ids"].astype("int64")
            parts.append(e.groupby(["source_game_id", "player_id"]).sec.sum())
        say(f"play-by-play {season}: {d.source_game_id.nunique()} games, {len(c)} close possessions")
    on = pd.concat(parts).groupby(level=[0, 1]).sum().rename("close_on").reset_index().rename(columns={"source_game_id": "game_id"})
    tc = pd.concat(team_close).rename("close_team").reset_index().rename(columns={"source_game_id": "game_id"})
    pg = pg.merge(on, how="left", on=["game_id", "player_id"]).merge(tc, how="left", on="game_id").fillna({"close_on": 0.0, "close_team": 0.0})
    pg = pg.sort_values("game_date")
    pg = pd.merge_asof(pg, tm[["team", "date", "strength"]].sort_values("date").rename(columns={"team": "opp", "date": "game_date", "strength": "opp_s"}),
                       on="game_date", by="opp", allow_exact_matches=False).fillna({"opp_s": 0.0})
    return pg, tm


def player_states(pg: pd.DataFrame) -> pd.DataFrame:
    """The player's state after each of his games (to be read strictly after that date)."""
    pg = pg.sort_values(["player_id", "game_date", "game_id"]).reset_index(drop=True)
    fit = pg[pg.season <= FIT_TO]; mu = fit.gs.sum() / max(fit.MIN.sum(), 1e-9)
    pid, mins, gs, pm = pg.player_id.to_numpy(), pg.MIN.to_numpy(float), pg.gs.to_numpy(float), pg.PLUS_MINUS.to_numpy(float)
    con, ctm, s = pg.close_on.to_numpy(float), pg.close_team.to_numpy(float), pg.opp_s.to_numpy(float); m48 = mins / 48.0
    out = np.zeros((len(pg), 7)); last = None
    for i in range(len(pg)):
        if pid[i] != last:
            gln = gld = gsn = gsd = pln = psn = A = B = Mc = Sw = Ss = Sm = Sss = Ssm = a5 = b5 = m5 = 0.0; last = pid[i]
        gln, gld = DL * gln + gs[i], DL * gld + mins[i]; gsn, gsd = DS * gsn + gs[i], DS * gsd + mins[i]
        pln, psn = DL * pln + pm[i], DS * psn + pm[i]
        A, B, Mc = DL * A + con[i], DL * B + ctm[i], DL * Mc + m48[i] * ctm[i]
        a5, b5, m5 = DS * a5 + con[i], DS * b5 + ctm[i], DS * m5 + m48[i] * ctm[i]
        Sw, Ss, Sm, Sss, Ssm = DL * Sw + 1.0, DL * Ss + s[i], DL * Sm + m48[i], DL * Sss + s[i] ** 2, DL * Ssm + s[i] * m48[i]
        out[i] = (36 * (gln + 60 * mu) / (gld + 60), 36 * (gsn + 60 * mu) / (gsd + 60), 48 * pln / (gld + 300), 48 * psn / (gsd + 300),
                  (A - Mc) / (B + 600), (Ssm - Ss * Sm / Sw) / (Sss - Ss * Ss / Sw + 5.0), (a5 - m5) / (b5 + 600))
    st = pd.DataFrame(out, columns=["gs36_long", "gs36_short", "pm48_long", "pm48_short", "close_rel", "strong_slope", "close_rel_short"])
    st["player_id"], st["game_date"] = pid, pg.game_date.to_numpy()
    say(f"league game score per minute (fitted seasons) {mu:.4f}")
    return st, mu


def walk_extras(rows, minutes):
    """behind and back blocks, over each opening's members; with the members' ids."""
    team_games, out = {}, []
    bad = 0
    for r in rows:
        ids_past = team_games.setdefault((r.team_id, r.season), [])
        bad += len(ids_past) != len(r.past)
        if r.started is not None and int(r.started.sum()) == 5:
            a = np.asarray(r.available, dtype=bool); m = len(a); prev = r.feats[:, F["prev_started"]] > 0; D = prev & ~a
            bench = (~prev & D.any()).astype(float); rt = rates(r.pairs, r.roles)
            tog, sec = r.pairs[..., P["together"]], r.pairs[..., P["seconds"]]
            edge = (1.0 - tog / (sec + APART_S)) * rt["fill"] * rt["plays_more"]; np.fill_diagonal(edge, 0.0)
            behind = D.astype(float) @ edge
            X = np.zeros((m, 8))
            X[:, 0] = bench * behind; X[:, 1] = bench * np.log(np.maximum(behind / max(D.sum(), 1), 1e-6)); X[:, 2] = behind
            past = r.past; G = len(past); due = np.zeros(m)
            for j in np.flatnonzero(a):
                if not G:
                    break
                av, st = past[:, j, 0], past[:, j, 1]; miss = np.flatnonzero(~av)
                if not len(miss):
                    continue
                u = miss[-1]; u0 = u
                while u0 > 0 and not av[u0 - 1]:
                    u0 -= 1
                pre_ix = np.flatnonzero(av[:u0])[-10:]
                if not len(pre_ix):
                    continue                                    # not on the team before the absence: an arrival, not a return
                pre = st[pre_ix].sum() / (len(pre_ix) + 1.0); k = G - 1 - u; pid = int(r.members[j])
                if k == 0:
                    X[j, 3] = pre
                elif not st[u + 1:].any() and k <= 5:
                    X[j, 4 if k == 1 else 5] = pre
                    since = np.mean([minutes.get((ids_past[t], pid), 0.0) for t in range(u + 1, G)])
                    before = np.mean([minutes.get((ids_past[t], pid), 0.0) for t in pre_ix])
                    X[j, 6] = pre * since / (before + 5.0); due[j] = pre
            gain = rt["starts_gained"].copy(); np.fill_diagonal(gain, 0.0); X[:, 7] = due @ gain
            out.append(((r.game_id, r.team_id), r.date, r.opponent, r.members[a].astype(np.int64), X[a]))
        if r.started is not None:
            ids_past.append(r.game_id)
    say(f"game log and game ids out of step in {bad} rows")
    return out


def main():
    OUT.mkdir(exist_ok=True)
    pg, tm = player_games(); say(f"player-games {len(pg)}")
    st, mu = player_states(pg)
    minutes = {(g, int(p)): float(x) for g, p, x in zip(pg.game_id, pg.player_id, pg.MIN)}
    rows, _ = Inputs.read(BEFORE).walk(); say(f"walk: {len(rows)} rows")
    ops = C.openings(rows); ex = walk_extras(rows, minutes); del rows
    assert len(ops) == len(ex) and all(o.key == e[0] for o, e in zip(ops, ex)), "openings out of step"
    say(f"openings {len(ops)}")
    # player states, read strictly before the date
    q = pd.DataFrame([(k, pid, pd.Timestamp(e[1])) for k, e in enumerate(ex) for pid in e[3].tolist()], columns=["k", "player_id", "game_date"])
    q["pos"] = q.groupby("k").cumcount()
    q = pd.merge_asof(q.sort_values("game_date"), st.sort_values("game_date"), on="game_date", by="player_id", allow_exact_matches=False)
    q = q.fillna({"gs36_long": 36 * mu, "gs36_short": 36 * mu, "pm48_long": 0.0, "pm48_short": 0.0, "close_rel": 0.0, "strong_slope": 0.0, "close_rel_short": 0.0})
    t = pd.DataFrame([(k, e[2], pd.Timestamp(e[1])) for k, e in enumerate(ex)], columns=["k", "opp", "game_date"])
    t = pd.merge_asof(t.sort_values("game_date"), tm[["team", "date", "strength"]].sort_values("date").rename(columns={"team": "opp", "date": "game_date"}),
                      on="game_date", by="opp", allow_exact_matches=False).fillna({"strength": 0.0}).set_index("k").strength
    q["strong_x_tonight"] = q.strong_slope * q.k.map(t)
    q = q.sort_values(["k", "pos"]); cols = NAMES[8:]; assert cols[-1] == "close_rel_short"; V = q[cols].to_numpy(np.float64); starts = np.r_[0, np.cumsum([len(e[3]) for e in ex])]
    for k, (o, e) in enumerate(zip(ops, ex)):
        o.extra = np.concatenate([e[4], V[starts[k]:starts[k + 1]]], axis=1).astype(np.float64); o.ids = e[3]
        assert len(o.extra) == len(o.started)
    with open(OUT / f"ops_to_{FIT_TO + 1}.pkl", "wb") as f:
        pickle.dump(dict(ops=ops, names=NAMES, mu=mu), f, protocol=pickle.HIGHEST_PROTOCOL)
    E = np.concatenate([o.extra for o in ops if o.season <= FIT_TO])
    say("fitted seasons, over available players: mean / sd / share nonzero")
    for n, col in zip(NAMES, E.T):
        say(f"   {n:20s} {col.mean():+.4f}  {col.std():.4f}  {(col != 0).mean():.3f}")
    say("done")


if __name__ == "__main__":
    main()

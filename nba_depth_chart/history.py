"""What is known about every player on a roster before a game, in one pass through the games in date order.

Every row describes a player as if available tonight, whether or not they are, so a chart can be read for any set of
available players. A date's rows are all written before any of that date's results are read: no result of a game can reach
its own rows or those of another game on the same date.

Player clock (earlier games the player was available for, for any team; a game they sat out counts as zero minutes)
    start_long, minutes_long, played_long   decayed means, time constant 25 games
    start_short, minutes_short              the same with 5 games
    returning                               missed at least one of this team's games since their last available one
    new_team                                their last available game was for another team
Team clock (this team)
    prev_started      started the team's most recent game with a complete rotation
    local_rate        starts / available games, this season
    local_games       available games, this season
    started_last2     started both of the team's last two games, this season
The decayed means are pulled toward the league's running mean with the weight of three games.
Recent play (every earlier game the box score lists the player as available for, any team, the rotation known or not; time
constants as above)
    game_score_short  game score per 36 minutes, 5 games, pulled toward the league's 0.3708 a minute by 60 minutes
    plus_minus_long   plus-minus per 48 minutes, 25 games, pulled toward zero by 300 minutes
    plus_minus_short  the same with 5 games

Replacement history, for ordered pairs (i out, j in), fading with every team game and halved at a new season
  by 0.97 a game (half gone after 23 games)
    subs        substitutions (within a period) in which i left and j came in
    chances     substitutions in which i left while j was available on the bench
    together    seconds both were on court;  seconds   j's seconds, in games both were available
    i_more      games i played longer than j;  compared   games in which either played
    out_start   games i was unavailable and j started;  out_games   games i was unavailable and j was available
  by 0.90 a game (half gone after 7 games): what the chart uses, chosen on 2023-24
    fills       places of i that j took: when several change at once, each entrant counts once, shared among the leavers by
                closeness of position (``nearness``)
    openings    as chances
    start_without, games_without    as out_start, out_games
    start_with, games_with          games both were available, and those j started

Game log (this team, this season): who was available and who started each earlier game with a complete rotation. It is kept
whole, because how alike an earlier game is to tonight depends on who is available tonight (``replacement.like_context``)."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from nba_depth_chart.games import PERIOD_S, T_REG, Listings

FEATURES = ["start_long", "start_short", "minutes_long", "played_long", "returning", "new_team", "prev_started", "local_rate", "local_games", "started_last2",
            "minutes_short", "game_score_short", "plus_minus_long", "plus_minus_short"]
GAME_SCORE_RATE = 0.3708                        # the league's game score a minute, 2018-19 to 2023-24
GAME_SCORE_MINUTES, PLUS_MINUS_MINUTES = 60.0, 300.0
SLOW, FAST = 0.97, 0.90
PAIR_FADE = {**dict.fromkeys(["subs", "chances", "together", "seconds", "i_more", "compared", "out_start", "out_games"], SLOW),
             **dict.fromkeys(["fills", "openings", "start_without", "games_without", "start_with", "games_with"], FAST)}
PAIR_STATS = list(PAIR_FADE)
TAU_SHORT, TAU_LONG, PRIOR_GAMES = 5.0, 25.0, 3.0
PRIOR = np.array([18.0, 0.8, 0.38])             # minutes, played, started: used until the league has any history
PAIR_DECAY, PAIR_SEASON = np.array(list(PAIR_FADE.values())), 0.5
NEAR_STEP = 0.7                                 # closeness of two positions falls by exp(-0.7) a step


@dataclass
class Player:
    short: np.ndarray = field(default_factory=lambda: np.zeros(3)); w_short: float = 0.0
    long: np.ndarray = field(default_factory=lambda: np.zeros(3)); w_long: float = 0.0
    n: int = 0
    team: int | None = None
    team_game: int | None = None                # number of their last available game on the team's count
    play_short: np.ndarray = field(default_factory=lambda: np.zeros(3))     # minutes, game score, plus-minus: decayed sums
    play_long: np.ndarray = field(default_factory=lambda: np.zeros(3))


@dataclass
class Team:
    season: int | None = None
    played: int = 0                             # games so far, every season
    available: dict = field(default_factory=dict); starts: dict = field(default_factory=dict)      # this season
    last_two: list = field(default_factory=list)                                                   # starting fives, this season
    five: frozenset = frozenset()               # the starting five of the last complete game
    index: dict = field(default_factory=dict); pairs: np.ndarray = field(default_factory=lambda: np.zeros((0, 0, len(PAIR_STATS))))
    pair_season: int | None = None
    log: np.ndarray = field(default_factory=lambda: np.zeros((0, 0, 2), dtype=bool))               # (complete games of this season, slots, [available, started])

    def slots(self, players) -> np.ndarray:
        for p in players:
            self.index.setdefault(int(p), len(self.index))
        m = len(self.index)
        if m > len(self.pairs):
            grown = np.zeros((m, m, len(PAIR_STATS))); grown[:len(self.pairs), :len(self.pairs)] = self.pairs; self.pairs = grown
        if m > self.log.shape[1]:
            wider = np.zeros((len(self.log), m, 2), dtype=bool); wider[:, :self.log.shape[1]] = self.log; self.log = wider
        return np.array([self.index[int(p)] for p in players], dtype=int)


@dataclass
class Game:
    """One team's side of a played game."""
    game_id: str; team_id: int; opponent: int; season: int; date: pd.Timestamp
    members: np.ndarray                         # (m,) everyone listed or seen on court, available players first
    available: np.ndarray                       # (m,) bool
    started: np.ndarray                         # (m,) bool
    seconds: np.ndarray                         # (m,) regulation seconds
    complete: bool                              # the rotation is known in every second
    packed: np.ndarray | None = None            # (T_REG, m) on court, packed along time
    play: np.ndarray | None = None              # (m, 3) minutes, game score, plus-minus; nan for a player the list does not make available

    def matrix(self) -> np.ndarray:
        return np.unpackbits(self.packed, axis=0, count=T_REG).astype(bool)


@dataclass
class Row:
    """What is known before a team's game."""
    game_id: str; team_id: int; opponent: int; season: int; date: pd.Timestamp
    members: np.ndarray; available: np.ndarray
    feats: np.ndarray                           # (m, len(FEATURES))
    roles: np.ndarray                           # (m, 6)
    pairs: np.ndarray                           # (m, m, len(PAIR_STATS))
    started: np.ndarray | None = None           # (m,) bool: the result, None for a game not played or not complete
    past: np.ndarray | None = None              # (games, m, 2) bool: the team's earlier complete games of this season, oldest first: available, started


def nearness(roles: np.ndarray) -> np.ndarray:
    """(m, m) in (0, 1]: how close two players' listed positions are (the weight of lineup_inference, per step from guard to centre)."""
    k = roles[:, :5] @ np.arange(5.0)
    return np.exp(-NEAR_STEP * np.abs(k[:, None] - k[None, :]))


def game_pairs(X: np.ndarray, available: np.ndarray, started: np.ndarray, near: np.ndarray) -> np.ndarray:
    """(m, m, stats) one game's contribution for (i out, j in)."""
    m = len(available); a = np.flatnonzero(available); A = X[:, a]; Xf = A.astype(np.float64); near = near[np.ix_(a, a)]
    change = np.flatnonzero((A[1:] != A[:-1]).any(1)) + 1
    change = change[change % PERIOD_S != 0]                                                        # openings of a period are not substitutions
    left = (A[change - 1] & ~A[change]).astype(np.float64); came = (~A[change - 1] & A[change]).astype(np.float64); bench = (~A[change - 1]).astype(np.float64)
    sec = Xf.sum(0); either = ((sec[:, None] > 0) | (sec[None, :] > 0)).astype(np.float64); one = np.ones((len(a), len(a)))
    chances = left.T @ bench; began = started[a].astype(np.float64)
    inside = dict(subs=left.T @ came, chances=chances, together=Xf.T @ Xf, seconds=sec[None, :] * one, i_more=(sec[:, None] > sec[None, :]) * either, compared=either,
                  fills=near * (left.T @ (came / np.maximum(left @ near, 1e-12))), openings=chances, start_with=began[None, :] * one, games_with=one)
    without = dict(out_start=np.outer(~available, started), out_games=np.outer(~available, available))
    without.update(start_without=without["out_start"], games_without=without["out_games"])
    out = np.zeros((m, m, len(PAIR_STATS)))
    for k, name in enumerate(PAIR_STATS):
        if name in inside:
            v = inside[name].copy(); np.fill_diagonal(v, 0.0); out[np.ix_(a, a, [k])] = v[..., None]
        else:
            out[:, :, k] = without[name]
    return out


class History:
    def __init__(self, listings: Listings):
        self.listings = listings; self.players: dict[int, Player] = {}; self.teams: dict[int, Team] = {}
        self.league = np.zeros(3); self.league_n = 0.0
        self.d_short, self.d_long = math.exp(-1 / TAU_SHORT), math.exp(-1 / TAU_LONG)

    def before(self, team_id: int, season: int, members) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(features, roles, pair sums) of a team's roster before its next game."""
        t = self.teams.setdefault(int(team_id), Team()); this = t.season == season
        prior = self.league / self.league_n if self.league_n else PRIOR
        last2 = t.last_two[0] & t.last_two[1] if this and len(t.last_two) == 2 else frozenset()
        F = np.zeros((len(members), len(FEATURES)))
        for k, p in enumerate(int(x) for x in members):
            s = self.players.get(p, Player())
            short = (PRIOR_GAMES * prior + s.short) / (PRIOR_GAMES + s.w_short); long = (PRIOR_GAMES * prior + s.long) / (PRIOR_GAMES + s.w_long)
            n = t.available.get(p, 0) if this else 0; ps, pl = s.play_short, s.play_long
            F[k] = (long[2], short[2], long[0], long[1], s.team == team_id and t.played - s.team_game - 1 >= 1, s.n > 0 and s.team != team_id,
                    p in t.five, t.starts.get(p, 0) / n if n else 0.0, n, p in last2, short[0],
                    36 * (ps[1] + GAME_SCORE_MINUTES * GAME_SCORE_RATE) / (ps[0] + GAME_SCORE_MINUTES), 48 * pl[2] / (pl[0] + PLUS_MINUS_MINUTES),
                    48 * ps[2] / (ps[0] + PLUS_MINUS_MINUTES))
        ix = t.slots(members); P = t.pairs[np.ix_(ix, ix)]
        if t.pair_season is not None and t.pair_season != season:
            P = P * PAIR_SEASON
        return F, self.roles(members, season), P

    def past(self, team_id: int, season: int, members) -> np.ndarray:
        """(games, m, 2) bool: in each of the team's earlier complete games of this season, oldest first, whether each of
        ``members`` was available and whether they started. A player who was not listed for a game was not available for it."""
        t = self.teams.setdefault(int(team_id), Team()); ix = t.slots(members)
        return t.log[:, ix].copy() if t.season == season else np.zeros((0, len(ix), 2), dtype=bool)

    def roles(self, members, season: int) -> np.ndarray:
        return np.stack([self.listings.role(int(p), season) for p in members]) if len(members) else np.zeros((0, 6))

    def add(self, g: Game) -> None:
        """Take in a played game."""
        t = self.teams.setdefault(g.team_id, Team())
        if t.season != g.season:
            t.season, t.available, t.starts, t.last_two, t.log = g.season, {}, {}, [], np.zeros((0, len(t.index), 2), dtype=bool)
        play = np.full((len(g.members), 3), np.nan) if g.play is None else g.play
        for p, av, st, sec, box in zip(g.members.tolist(), g.available, g.started, g.seconds, play):
            if not av:
                continue
            s = self.players.setdefault(p, Player())
            if not np.isnan(box[0]):
                s.play_short = s.play_short * self.d_short + box; s.play_long = s.play_long * self.d_long + box
            if g.complete:
                y = np.array([sec / 60.0, float(sec > 0), float(st)])
                s.short = s.short * self.d_short + y; s.w_short = s.w_short * self.d_short + 1.0
                s.long = s.long * self.d_long + y; s.w_long = s.w_long * self.d_long + 1.0
                s.n += 1; self.league += y; self.league_n += 1.0
            s.team, s.team_game = g.team_id, t.played
            t.available[p] = t.available.get(p, 0) + 1; t.starts[p] = t.starts.get(p, 0) + int(st)
        five = frozenset(g.members[g.started].tolist())
        t.last_two = (t.last_two + [five])[-2:]
        t.played += 1
        if g.complete:
            if len(five) == 5:
                t.five = five
            if t.pair_season is not None and t.pair_season != g.season:
                t.pairs *= PAIR_SEASON
            t.pair_season = g.season
            ix = t.slots(g.members); t.pairs *= PAIR_DECAY
            t.pairs[np.ix_(ix, ix)] += game_pairs(g.matrix(), g.available, g.started, nearness(self.roles(g.members, g.season)))
            entry = np.zeros((1, t.log.shape[1], 2), dtype=bool); entry[0, ix, 0], entry[0, ix, 1] = g.available, g.started
            t.log = np.concatenate([t.log, entry])


def walk(games, history: History):
    """Yield a Row for every team-game, date by date; each date's games are taken in after its rows are written."""
    by_date: dict = {}
    for g in games:
        by_date.setdefault(g.date, []).append(g)
    for date in sorted(by_date):
        today = sorted(by_date[date], key=lambda g: (g.game_id, g.team_id))
        for g in today:
            F, R, P = history.before(g.team_id, g.season, g.members)
            yield Row(g.game_id, g.team_id, g.opponent, g.season, g.date, g.members, g.available, F, R, P, g.started if g.complete else None,
                      history.past(g.team_id, g.season, g.members))
        for g in today:
            history.add(g)
            g.packed = None                                                                        # not needed again


def load_games(games: pd.DataFrame, roster: pd.DataFrame, stints_of) -> list[Game]:
    """Both teams' sides of every game. ``roster``: ``games.rosters``; ``stints_of(season)`` returns that season's stints."""
    from nba_depth_chart.games import PLAY, complete, court_matrix
    roster = roster.reset_index(drop=True); box_play = roster[PLAY].to_numpy(np.float64)
    listed = {k: (g.player_id.to_numpy(), g.available.to_numpy(), g.starter_box.to_numpy(), box_play[g.index.to_numpy()])
              for k, g in roster.groupby(["game_id", "team_id"], sort=False)}
    out = []
    for season, gs in games.groupby("season", sort=True):
        st = stints_of(int(season)); st = st[st.game_id.isin(gs.game_id)]
        periods = st.groupby("game_id").period.max().to_dict()
        paths = {k: (g.start_time.to_numpy(), g.end_time.to_numpy(), g.player_id.to_numpy()) for k, g in st.groupby(["game_id", "team_id"], sort=False)}
        for r in gs.itertuples(index=False):
            for team, opp in sorted(((int(r.home_team_id), int(r.away_team_id)), (int(r.away_team_id), int(r.home_team_id)))):
                ids, av, box, play = listed.get((r.game_id, team), (np.zeros(0, np.int64), np.zeros(0, bool), np.zeros(0, bool), np.zeros((0, len(PLAY)))))
                X = on = None; ok = False
                if (r.game_id, team) in paths:
                    X, on = court_matrix(*paths[(r.game_id, team)]); ok = complete(X, int(periods[r.game_id])) and len(ids) > 0
                av_ids = set(ids[av].tolist()) | (set(on.tolist()) if ok else set())                # on court means available, whatever the list says
                members = np.array(sorted(av_ids) + sorted(set(ids.tolist()) - av_ids), dtype=np.int64)
                if not len(members):
                    continue
                M = np.zeros((T_REG, len(members)), dtype=bool) if ok else None; pos = {p: k for k, p in enumerate(members.tolist())}
                if ok:
                    M[:, [pos[p] for p in on.tolist()]] = X
                starters = set(on[X[0]].tolist()) if ok else set(ids[box].tolist()); line = {p: k for k, p in enumerate(ids.tolist())}
                out.append(Game(r.game_id, team, opp, int(season), r.game_date, members, np.array([p in av_ids for p in members.tolist()]),
                                np.array([p in starters for p in members.tolist()]), M.sum(0) if ok else np.zeros(len(members)), ok,
                                np.packbits(M, axis=0) if ok else None,
                                np.array([play[line[p]] if p in line else np.full(len(PLAY), np.nan) for p in members.tolist()]).reshape(len(members), len(PLAY))))
    return out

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
Recent play (every earlier game the box score lists the player as available for, any team, the rotation known or not, but a line
whose minutes are outside [0, 70]: ``games.MAX_MINUTES``; time constants as above)
    game_score_short  game score per 36 minutes, 5 games, pulled toward the league's 0.3708 a minute by 60 minutes
    plus_minus_long   plus-minus per 48 minutes, 25 games, pulled toward zero by 300 minutes
    plus_minus_short  the same with 5 games
The team's last game (this season; all zero before the team's first game of the season with a complete rotation, but the margin)
    promoted_half     did not start the last complete game, and was on court when its second half began (second 1441)
    pulled_half       started it, and was not on court when its second half began
    minutes_starter   for a starter of it: their regulation minutes in it (from the stints) less minutes_long
    minutes_reserve   the same for a player who was available for it and did not start it
    margin_starter    for a starter of it: the team's points less the opponent's in the team's last game, any game (zero
                      before the season's second game)
    start_run         for a starter of it: how many of this season's complete games they were available for they started in a
                      row, up to it

The numbers here are those of every chart fitted before 22 December 2026. A chart may keep its own (``WALK``, saved with its
weights among ``replacement.CONSTANTS``): ``History(constants=...)`` walks with them.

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
whole, because how alike an earlier game is to tonight depends on who is available tonight (``replacement.like_context``).

Window (this team, this season; ``window``): for each of the team's last ``WINDOW`` games, any game, oldest first, what the box score
and the inactive list say of a player: on the list, counted out, a starter, his minutes over 48; and how long ago the game was. A
chart whose network reads it (``net.Net.window``) has each player's own; no other chart uses it."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from nba_depth_chart.games import PERIOD_S, T_REG, Listings

FEATURES = ["start_long", "start_short", "minutes_long", "played_long", "returning", "new_team", "prev_started", "local_rate", "local_games", "started_last2",
            "minutes_short", "game_score_short", "plus_minus_long", "plus_minus_short", "promoted_half", "pulled_half", "minutes_starter", "minutes_reserve",
            "margin_starter", "start_run"]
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
HALF_S = 1441                                   # the second at which a game's second-half five is read (the half begins at 1440)
MARGIN_CLIP = 30.0                              # the last margin counts up to 30 points either way (``chart.priority_inputs``)
WINDOW = 10                                     # the team's last games a player's window holds (``window``)
WINDOW_ENTRIES = ["on_list", "out", "started", "minutes_48", "days", "missing"]
WINDOW_DAYS = 31.0                              # days is log(1 + days since the game) / log(WINDOW_DAYS)
# The numbers of the walk a chart may set for itself, saved with its weights (``replacement.CONSTANTS``). play_games: the time
# constants of recent play; clock_games: of the player's clock; clock_prior_games: the clock's pull toward the league's mean;
# pair_fade: the fades of the slow and the fast pair counts (``PAIR_FADE``).
WALK = dict(near_step=NEAR_STEP, game_score_rate=GAME_SCORE_RATE, game_score_minutes=GAME_SCORE_MINUTES, plus_minus_minutes=PLUS_MINUS_MINUTES,
            play_games=[TAU_SHORT, TAU_LONG], clock_games=[TAU_SHORT, TAU_LONG], clock_prior_games=PRIOR_GAMES, pair_fade=[SLOW, FAST], pair_season=PAIR_SEASON)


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
    half: frozenset = frozenset()               # on court when the second half of the last complete game of this season began
    minutes: dict = field(default_factory=dict) # regulation minutes in that game, from the stints
    margin: float = 0.0                         # points less the opponent's in the last game of this season, any game
    recent: tuple = ()                          # the last WINDOW games of this season, any game, oldest first: (date, {player: (1, out, started, minutes / 48)})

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
    half_five: np.ndarray | None = None         # (m,) bool: on court at second HALF_S, from the stints as they are (not rounded)
    stint_minutes: np.ndarray | None = None     # (m,) regulation minutes, from the stints as they are
    margin: float = float("nan")                # the team's points less the opponent's; nan if not known
    listed: np.ndarray | None = None            # (m, 4) what the list says, for the window: on it, counted out by it, a starter by the box
                                                # score, box minutes (zero for a player counted out or a line not used). Without it
                                                # (a game made by hand), every member is on the list, with the walk's own numbers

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
    recent: tuple = ()                          # the team's last WINDOW games of this season before the row was written (``Team.recent``)
    as_of: pd.Timestamp | None = None           # the date the window's days are counted to, when it is not ``date`` (a row of a game to come)


def window(r: Row) -> np.ndarray:
    """(m, WINDOW, len(WINDOW_ENTRIES)): each member's window, the team's last WINDOW games of the season before the row, oldest first.

    on_list      the box score or the inactive list names him for that game
    out          it names him and counts him out (``games.rosters``, with the chart's rule of who is available)
    started      the box score marks him a starter
    minutes_48   his box score minutes over 48 (zero when he is counted out, and for a line ``games.rosters`` does not use)
    days         log(1 + days from that game to the row's date) / log(WINDOW_DAYS), the same for every member
    missing      1 where the season has fewer than WINDOW earlier games: the first slots, whose other entries are zero

    A member the list of a game does not name has zeros there but days. Every game of the team counts, its rotation known or not."""
    out = np.zeros((len(r.members), WINDOW, len(WINDOW_ENTRIES))); n = len(r.recent); out[:, :WINDOW - n, -1] = 1.0
    date = pd.Timestamp(r.date if r.as_of is None else r.as_of); members = r.members.tolist()
    for k, (d, lst) in enumerate(r.recent, start=WINDOW - n):
        out[:, k, 4] = np.log1p((date - pd.Timestamp(d)).days) / np.log(WINDOW_DAYS)
        for q, p in enumerate(members):
            if p in lst:
                out[q, k, :4] = lst[p]
    return out


def nearness(roles: np.ndarray, near_step: float = NEAR_STEP) -> np.ndarray:
    """(m, m) in (0, 1]: how close two players' listed positions are (the weight of lineup_inference, per step from guard to centre)."""
    k = roles[:, :5] @ np.arange(5.0)
    return np.exp(-near_step * np.abs(k[:, None] - k[None, :]))


def start_run(log: np.ndarray) -> int:
    """How many of the games a player was available for they started in a row, back from the last of them; ``log``: (games, 2)
    available, started, as ``Team.log`` keeps it."""
    began = log[log[:, 0], 1]
    return len(began) if began.all() else int(np.argmin(began[::-1]))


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
    def __init__(self, listings: Listings, constants: dict | None = None):
        """``constants``: a chart's own numbers of the walk (keys of ``WALK``; other keys are left to ``replacement``); the default,
        those of every chart fitted before 22 December 2026."""
        k = {**WALK, **{n: v for n, v in (constants or {}).items() if n in WALK}}
        self.listings = listings; self.players: dict[int, Player] = {}; self.teams: dict[int, Team] = {}
        self.league = np.zeros(3); self.league_n = 0.0
        self.d_short, self.d_long = (math.exp(-1 / t) for t in k["clock_games"])
        self.p_short, self.p_long = (math.exp(-1 / t) for t in k["play_games"])
        self.prior_games, self.near_step, self.pair_season = float(k["clock_prior_games"]), float(k["near_step"]), float(k["pair_season"])
        self.decay = np.where(PAIR_DECAY == SLOW, float(k["pair_fade"][0]), float(k["pair_fade"][1]))
        self.rate, self.rate_minutes, self.pm_minutes = float(k["game_score_rate"]), float(k["game_score_minutes"]), float(k["plus_minus_minutes"])

    def before(self, team_id: int, season: int, members) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(features, roles, pair sums) of a team's roster before its next game."""
        t = self.teams.setdefault(int(team_id), Team()); this = t.season == season
        prior = self.league / self.league_n if self.league_n else PRIOR; g = self.prior_games
        last2 = t.last_two[0] & t.last_two[1] if this and len(t.last_two) == 2 else frozenset()
        ix = t.slots(members); log = t.log[:, ix] if this else np.zeros((0, len(ix), 2), dtype=bool)
        there = log[-1, :, 0] if len(log) else np.zeros(len(ix), dtype=bool)                       # available for the last complete game
        half, minutes = (t.half, t.minutes) if this else (frozenset(), {}); margin = t.margin if this and math.isfinite(t.margin) else 0.0
        F = np.zeros((len(members), len(FEATURES)))
        for k, p in enumerate(int(x) for x in members):
            s = self.players.get(p, Player())
            short = (g * prior + s.short) / (g + s.w_short); long = (g * prior + s.long) / (g + s.w_long)
            n = t.available.get(p, 0) if this else 0; ps, pl = s.play_short, s.play_long
            inc = p in t.five; gap = minutes.get(p, 0.0) - long[0] if there[k] else 0.0
            F[k] = (long[2], short[2], long[0], long[1], s.team == team_id and t.played - s.team_game - 1 >= 1, s.n > 0 and s.team != team_id,
                    inc, t.starts.get(p, 0) / n if n else 0.0, n, p in last2, short[0],
                    36 * (ps[1] + self.rate_minutes * self.rate) / (ps[0] + self.rate_minutes), 48 * pl[2] / (pl[0] + self.pm_minutes),
                    48 * ps[2] / (ps[0] + self.pm_minutes),
                    not inc and p in half, inc and there[k] and p not in half, gap if inc else 0.0, 0.0 if inc else gap, margin if inc else 0.0,
                    start_run(log[:, k]) if inc else 0)
        P = t.pairs[np.ix_(ix, ix)]
        if t.pair_season is not None and t.pair_season != season:
            P = P * self.pair_season
        return F, self.roles(members, season), P

    def past(self, team_id: int, season: int, members) -> np.ndarray:
        """(games, m, 2) bool: in each of the team's earlier complete games of this season, oldest first, whether each of
        ``members`` was available and whether they started. A player who was not listed for a game was not available for it."""
        t = self.teams.setdefault(int(team_id), Team()); ix = t.slots(members)
        return t.log[:, ix].copy() if t.season == season else np.zeros((0, len(ix), 2), dtype=bool)

    def recent(self, team_id: int, season: int) -> tuple:
        """The team's last WINDOW games of this season, oldest first, as ``Row.recent`` holds them; none before its first."""
        t = self.teams.setdefault(int(team_id), Team())
        return t.recent if t.season == season else ()

    def roles(self, members, season: int) -> np.ndarray:
        return np.stack([self.listings.role(int(p), season) for p in members]) if len(members) else np.zeros((0, 6))

    def add(self, g: Game) -> None:
        """Take in a played game."""
        t = self.teams.setdefault(g.team_id, Team())
        if t.season != g.season:
            t.season, t.available, t.starts, t.last_two, t.log = g.season, {}, {}, [], np.zeros((0, len(t.index), 2), dtype=bool)
            t.half, t.minutes, t.recent = frozenset(), {}, ()
        t.margin = g.margin
        lst = np.stack([np.ones(len(g.members)), ~g.available, g.started, g.seconds / 60.0], 1) if g.listed is None else g.listed
        t.recent = (*t.recent, (g.date, {p: (1.0, float(v[1]), float(v[2]), float(v[3]) / 48.0) for p, v in zip(g.members.tolist(), lst) if v[0]}))[-WINDOW:]
        play = np.full((len(g.members), 3), np.nan) if g.play is None else g.play
        for p, av, st, sec, box in zip(g.members.tolist(), g.available, g.started, g.seconds, play):
            if not av:
                continue
            s = self.players.setdefault(p, Player())
            if not np.isnan(box[0]):
                s.play_short = s.play_short * self.p_short + box; s.play_long = s.play_long * self.p_long + box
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
                t.pairs *= self.pair_season
            t.pair_season = g.season
            ix = t.slots(g.members); t.pairs *= self.decay
            t.pairs[np.ix_(ix, ix)] += game_pairs(g.matrix(), g.available, g.started, nearness(self.roles(g.members, g.season), self.near_step))
            entry = np.zeros((1, t.log.shape[1], 2), dtype=bool); entry[0, ix, 0], entry[0, ix, 1] = g.available, g.started
            t.log = np.concatenate([t.log, entry])
            t.half = frozenset(g.members[g.half_five].tolist()) if g.half_five is not None else frozenset()
            t.minutes = dict(zip(g.members.tolist(), g.stint_minutes.tolist())) if g.stint_minutes is not None else {}


def walk(games, history: History, with_games: bool = False):
    """Yield a Row for every team-game, date by date; each date's games are taken in after its rows are written. ``with_games``:
    yield (Row, Game), the game's rotation there until the next date's rows are written."""
    by_date: dict = {}
    for g in games:
        by_date.setdefault(g.date, []).append(g)
    for date in sorted(by_date):
        today = sorted(by_date[date], key=lambda g: (g.game_id, g.team_id))
        for g in today:
            F, R, P = history.before(g.team_id, g.season, g.members)
            r = Row(g.game_id, g.team_id, g.opponent, g.season, g.date, g.members, g.available, F, R, P, g.started if g.complete else None,
                    history.past(g.team_id, g.season, g.members), history.recent(g.team_id, g.season))
            yield (r, g) if with_games else r
        for g in today:
            history.add(g)
            g.packed = None                                                                        # not needed again


def stint_numbers(start: np.ndarray, end: np.ndarray, player: np.ndarray) -> tuple[set, dict]:
    """(players on court at second HALF_S, regulation minutes by player) of one team-game, from its stints as they are."""
    start, end, player = np.asarray(start, dtype=float), np.asarray(end, dtype=float), np.asarray(player, dtype=np.int64)
    half = set(player[(start <= HALF_S) & (end > HALF_S)].tolist()); reg = start < T_REG
    ids, at = np.unique(player[reg], return_inverse=True); seconds = np.bincount(at, weights=np.minimum(end[reg], T_REG) - start[reg], minlength=len(ids))
    return half, dict(zip(ids.tolist(), (seconds / 60).tolist()))


def load_games(games: pd.DataFrame, roster: pd.DataFrame, stints_of) -> list[Game]:
    """Both teams' sides of every game. ``roster``: ``games.rosters``; ``stints_of(season)`` returns that season's stints. The
    margin comes from ``home_pts`` and ``away_pts`` when ``games`` has them."""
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
            points = {int(r.home_team_id): float(getattr(r, "home_pts", np.nan)), int(r.away_team_id): float(getattr(r, "away_pts", np.nan))}
            for team, opp in sorted(((int(r.home_team_id), int(r.away_team_id)), (int(r.away_team_id), int(r.home_team_id)))):
                ids, av, box, play = listed.get((r.game_id, team), (np.zeros(0, np.int64), np.zeros(0, bool), np.zeros(0, bool), np.zeros((0, len(PLAY)))))
                X = on = None; ok = False; half, minutes = set(), {}
                if (r.game_id, team) in paths:
                    X, on = court_matrix(*paths[(r.game_id, team)]); ok = complete(X, int(periods[r.game_id])) and len(ids) > 0
                    half, minutes = stint_numbers(*paths[(r.game_id, team)])
                av_ids = set(ids[av].tolist()) | (set(on.tolist()) if ok else set())                # on court means available, whatever the list says
                members = np.array(sorted(av_ids) + sorted(set(ids.tolist()) - av_ids), dtype=np.int64)
                if not len(members):
                    continue
                M = np.zeros((T_REG, len(members)), dtype=bool) if ok else None; pos = {p: k for k, p in enumerate(members.tolist())}
                if ok:
                    M[:, [pos[p] for p in on.tolist()]] = X
                starters = set(on[X[0]].tolist()) if ok else set(ids[box].tolist()); line = {p: k for k, p in enumerate(ids.tolist())}
                lst = np.array([(1.0, not av[line[p]], box[line[p]], play[line[p], 0] if av[line[p]] and not np.isnan(play[line[p], 0]) else 0.0) if p in line
                                else (0.0, 0.0, 0.0, 0.0) for p in members.tolist()], dtype=np.float64).reshape(len(members), 4)
                out.append(Game(r.game_id, team, opp, int(season), r.game_date, members, np.array([p in av_ids for p in members.tolist()]),
                                np.array([p in starters for p in members.tolist()]), M.sum(0) if ok else np.zeros(len(members)), ok,
                                np.packbits(M, axis=0) if ok else None,
                                np.array([play[line[p]] if p in line else np.full(len(PLAY), np.nan) for p in members.tolist()]).reshape(len(members), len(PLAY)),
                                np.array([p in half for p in members.tolist()], dtype=bool), np.array([minutes.get(p, 0.0) for p in members.tolist()]),
                                points[team] - points[opp], lst))
    return out

# The depth chart: how it was chosen

The full specification, with every definition and weight, is `docs/depth_chart.pdf` (source: `docs/depth_chart.tex`). This note gives the
law in brief, the choices behind it, and what did not help. The theory that the pair inputs come from is `docs/theory/depth_chart_theory.pdf`.

Version `2026-12-28_pair_net`, in service since 28 December 2026, is `2026-12-22_last_game` with a pair network fitted beside it
(`net.py`; `docs/literature_ideas.md`, idea 7; the specification's "A learned energy beside the chart"). This document describes the
inputs and their choice, which are those of `2026-12-22_last_game`, in service from 22 to 28 December 2026; before it `2026-12-20_depth_edge` (from 20 December) and
`2026-12-19_replacement`. To the chart of 20 December it adds recent play, a starter's first game back and how far a player stands
behind the missing starters (below), and what the team's last game showed, shapes of the clock's inputs, terms of the whole five and
numbers of its own ("Every remaining avenue"). It counts who was available as corrected on 21 December ("Who was available"). Fitted
beside them: `2026-12-20_recent_play`, `2026-12-21_depth_edge_availability` and `2026-12-21_recent_play_availability`.
`docs/production_model.md` gives every learned number of the chart in service, and how it was trained.

Code: `history.py` (what is known before a game, recent play included), `replacement.py` (who replaces whom, and who stands behind
whom), `chart.py` (the law and its fit), `tables.py` (the outputs), `describe.py` (the document of the chart in service).

## Terms

The inputs have basketball terms, used from 24 December 2026 on; the sections below were written earlier and use the code
names, which the weights are still stored under (stored versions and the rotation model read them by name). For a pair, j is the
player who might come in (or start), i one who goes out (or is missing), c a teammate who stays on the floor. The same table is in
the specification (appendix C) and in `docs/production_model.md`.

| term | code names | what it measures |
|---|---|---|
| subs-in-for rate | `fill`, `fills_missing`, `filled_by_missing` | how often j has checked in when i went to the bench with j available on it; when several change at once, each player coming in is shared among those going out by closeness of position; pulled toward the league's rate for players that many positions apart |
| position match | `near` | how close their listed positions are on PG, SG, SF, PF, C: 1 for the same spot, $\times e^{-0.2}$ a step |
| time apart | `apart` | the share of j's minutes played without i on the floor |
| plays behind | `plays_less` | how often i has played more minutes than j in a game they both played |
| backup | `edge`, `depth_edge_starters`, `depth_edge_other`, `behind_missing` | time apart × subs-in-for rate × plays behind: j seldom plays beside i, checks in for i, and plays less (the depth edge) |
| shares the floor | `lift` | how much more j and c have been on the floor together than their minutes alone would give |
| same spot | `conflict` | close positions, and seldom on the floor together |
| two bigs, two guards | `bigs`, `guards`, `two_bigs`, `two_guards` | both are bigs (PF, C), or both guards (PG, SG) |
| recent minutes | `minutes_short_48` | minutes a game, weighted to the last two games (time constant 2), / 48 |
| minutes | `minutes_long_48` | minutes a game over a longer run (time constant 25 games), / 48 |
| starter rate | `start_long_logit` | how often the player starts (time constant 25 games), as log-odds |
| plays when available | `played_long` | the share of the games the player was available for in which the player played |

## The law

For the set A of available players, every five S ⊂ A starts with probability

```math
\begin{aligned}
P(S \mid A) &= \frac{\exp u(S)}{\sum_{B \subset A,\ |B| = 5} \exp u(B)} \\
u(S) &= \sum_{i \in S} \bigl[\text{priority}_i + \text{vacancy}_i(A) + \text{opponent}_i\bigr] + \sum_{\text{pairs in } S} \text{competition}_{ij}
\end{aligned}
```

- **priority**: the player's own record. Decayed start rates and minutes (time constants of 25 and 5 games), share of games
  played, starts this season, whether they started the last game or the last two, whether they return from an absence or come
  from another team. In the chart of recent play also game score and plus-minus from the box score (below).
- **vacancy**: replacement history with the starters who are missing or just back, and how often the player started the season's
  earlier games with the same core players available (below). In the chart of recent play also a starter's first game back, and
  how far the player stands behind the missing starters.
- **opponent**: guard, big and height against the same of the opponent's projected starters.
- **competition**: two players at one position, two bigs, two guards; and, from the two players' own history, how far one stands
  behind the other, how alike and apart they are, and how much they play together (below).

The fit is exact penalised maximum likelihood over all fives (ridge 0.01).

## Who comes in for whom

The idea comes from lineup_inference (`nba_substitutions`). For an ordered pair (i goes out, j comes in), before each game:

```math
\mathrm{fill}_{ij} = \frac{\sum_g w_g \cdot (\text{places of } i \text{ that } j \text{ took}) + 3\, r_d}{\sum_g w_g \cdot (\text{times } i \text{ went out with } j \text{ on the bench}) + 3}
```

- `w_g` = 0.90 per team game, halved at a new season.
- When several players change at once, each entrant counts once, shared among the leavers by closeness of position:
  exp(−0.7 × steps apart) on guard, guard-forward, forward, forward-center, center.
- `r_d` is the league's rate for players d steps apart: 22%, 16%, 9%, 4%, 2%.

`starts_gained_ij` is j's share of starts in the games i missed less the share in games both were available, weighed by g / (g + 3)
for g games missed.

A starter of the last game who is not available is *missing*; an available player who missed at least one game is *back*.

| input for player j | weight | on 19 Dec. | reads |
|---|---:|---:|---|
| place_open | +1.47 | +2.48 | a starter is missing and j did not start the last game |
| fills_missing | +0.32 | +0.40 | log of the mean `fill` of j for the missing |
| filled_by_missing | +0.29 | +0.50 | log of the mean `fill` of the missing for j |
| starts_gained_missing | +1.11 | +2.27 | sum of `starts_gained` over the missing |
| starts_gained_returning | −1.69 | −3.14 | sum of `starts_gained` over those who are back, times their recent start rate: what j may now lose |
| starts_like_context | +2.09 | | how much more often j started the season's earlier games like tonight's than all of them (below) |

## Who stands behind whom

Added on 20 December 2026. A depth chart says who backs up whom, and leaves three traces: j is behind i if the two are seldom on
court together, j takes i's place when i goes out, and j plays less than i. For two players, over the games both were available
(0.97 per team game, halved at a new season), with T the seconds together, s_ij the seconds of j, and G the games in which either
played:

```math
\begin{aligned}
\mathrm{apart}_{ij} &= 1 - \frac{T}{s_{ij} + 600} \\
\text{depth edge} &= \mathrm{apart}_{ij}\, \mathrm{fill}_{ij}\, \mathrm{plays\ more}_{ij} + (\text{the same with } i \text{ and } j \text{ exchanged}) \\
\text{conflict} &= e^{-0.7 \times \text{steps apart}}\, (\mathrm{apart}_{ij} + \mathrm{apart}_{ji}) \\
\text{lift} &= \log \frac{T + 600}{s_{ij}\, s_{ji} / (2880\, G) + 600}
\end{aligned}
```

`plays_more_ij` = (games i played longer + 1) / (G + 2). The 600 seconds are ten minutes of play; 2880 is a game. A pair with no
history has a depth edge equal to the league's fill rate for its positions, conflict twice the closeness, and lift zero.

Each is summed over the ten pairs of a five.

| input for a pair | weight | reads |
|---|---:|---|
| depth_edge_starters | −0.49 | the depth edge, when both started the team's last game |
| depth_edge_other | −3.11 | the depth edge of any other pair: a player seldom starts beside the one he backs up |
| conflict | −0.45 | alike in position and seldom on court together |
| lift | +0.27 | on court together more than their minutes alone would give |

Beside these the weight of `same_position` turns from −0.26 to +0.19: listed position no longer carries the competition.

**Earlier games like tonight's** (`starts_like_context`). The core is the eight listed players with the most minutes a game (long
average; ties to the smaller id), available tonight or not. An earlier game of the season with a complete rotation counts with weight
exp(−d) × 0.98^age: d core players whose availability differs from tonight's, age games since. With n the weighted games j was
available for and k those j started, the input is n / (n + 1) × (k / n − j's start rate this season with the team), and zero without
any such game.

## Recent play, the first game back, and who stands behind the missing

These inputs are in the chart `2026-12-20_recent_play`, in `2026-12-22_last_game`, and in the chart in service, `2026-12-28_pair_net`.

**Recent play** (`history.History`). Take every earlier game in which the box score lists the player as available, for any team and
whether or not the rotation is known. For the k-th of K such games let m be minutes, q plus-minus, and s the game score,
PTS + 0.4 FGM − 0.7 FGA − 0.4 (FTA − FTM) + 0.7 OREB + 0.3 DREB + STL + 0.7 AST + 0.7 BLK − 0.4 PF − TOV, and let the weight be
w = exp(−(K − k) / τ):

```math
\begin{aligned}
\text{game score, short} &= 36 \cdot \frac{\sum w\, s + 60 \times 0.3708}{\sum w\, m + 60} && \tau = 5 \\
\text{plus-minus, long} &= 48 \cdot \frac{\sum w\, q}{\sum w\, m + 300} && \tau = 25 \\
\text{plus-minus, short} &= 48 \cdot \frac{\sum w\, q}{\sum w\, m + 300} && \tau = 5
\end{aligned}
```

The first is game score per 36 minutes, pulled toward the league's rate (0.3708 a minute in 2018-19 to 2023-24) by 60 minutes of
play. The others are plus-minus per 48 minutes, pulled toward zero by 300 minutes. A player with no history has 13.3 and 0. The
chart uses a tenth of each.

**The first game back** (`replacement.first_game_back`). Suppose j can play tonight, was not available for the team's last game
with a complete rotation, and was available for an earlier one this season. Then the input is starts / (games + 1) over j's last
(at most) ten available games before the absence. Otherwise it is zero.

**Behind the missing** (`replacement.edges`). With D the starters of the last game who are missing,

```math
\text{behind missing}_j = \sum_{i \in D} \mathrm{apart}_{ij}\, \mathrm{fill}_{ij}\, \mathrm{plays\ more}_{ij}
```

This is the depth edge in one direction, j behind i. It is not limited to players who did not start the last game: a starter can stand
behind another and move up.

| input for player j | weight | reads |
|---|---:|---|
| game_score_short_10 | +0.50 | game score per 36 minutes, 5 games, / 10 |
| plus_minus_long_10 | +0.27 | plus-minus per 48 minutes, 25 games, / 10 |
| plus_minus_short_10 | +0.46 | plus-minus per 48 minutes, 5 games, / 10 |
| first_game_back | +1.17 | a starter's first game back |
| behind_missing | +1.71 | how far j stands behind the missing starters |

Beside these, the weight of `returning` turns from +0.36 to −0.17. The first game back now says which returning players start,
and the indicator covers everyone else. Every weight of this chart is in `docs/depth_chart.pdf`, Appendix B.

## How the inputs were chosen

Each form was fitted to 2018-19 to 2022-23 and scored on the 2,460 openings of 2023-24.

### The chart of 19 December 2026: recent minutes and the replacement history

| form | log loss | a starter missing | five right | a starter missing |
|---|---:|---:|---:|---:|
| plain | 1.306 | 2.461 | 68.0% | 31.0% |
| + recent minutes | 1.271 | 2.383 | 68.1% | 30.7% |
| + recent minutes and the first six replacement inputs (every pair counts, 0.97 a game) | 1.219 | 2.212 | 71.3% | 39.8% |
| + recent minutes, place_open, fills_missing | 1.218 | 2.201 | 70.0% | 36.8% |
| + filled_by_missing | 1.212 | 2.187 | 70.5% | 38.4% |
| + starts_gained_missing | 1.204 | 2.159 | 71.2% | 41.0% |
| + starts_gained_returning (chosen) | 1.172 | 2.107 | 72.2% | 42.4% |

Each row from the fourth on adds one input to the row above it.

How to count was settled on the 415 games of 2023-24 in which one starter was missing and the other four started: which
player took the place? The plain chart has a loss of 1.627 there. Adding one rate: every pair counts 1.390; one-for-one changes
only, as a logarithm, 1.309; shared by position, as a logarithm, 1.297; the same with the league rate by position 1.291, and with
a memory of 0.90 a game 1.267. Memories from 0.80 to 0.93 are within 0.012 of each other.

**What did not help**

- Rank among tonight's available players (by minutes, by starts, within position, in the top five): 1.2707 → 1.2702 beside
  recent minutes. The law already compares every player with the others available.
- Only the first time a starter goes out in a game (1.411), time on court together, height, and minutes gained without the missing
  player, beside the inputs above.
- lineup_inference's own score, D = minutes advantage × rate × (rate + reverse rate) × position, used alone to fill the place:
  the right player in 29.8% of the 2024-25 cases. The player with the most minutes: 36.3%.

### The chart of 20 December 2026: the pair's own history and the earlier games like tonight's

The theory suggested five inputs: the depth edge, conflict, lift, mutual fill (`fill_ij + fill_ji`) and the start rate in like games.
Each alone beside the chart of 19 December:

| form | log loss | a starter missing | five right | a starter missing |
|---|---:|---:|---:|---:|
| chart of 19 December | 1.172 | 2.107 | 72.2% | 42.4% |
| + depth edge, one weight | 1.122 | 1.988 | 73.2% | 45.3% |
| + conflict | 1.134 | 2.035 | 72.0% | 42.4% |
| + mutual fill | 1.142 | 2.034 | 72.9% | 44.1% |
| + lift | 1.148 | 2.067 | 72.6% | 43.6% |
| + start rate in like games | 1.159 | 2.098 | 72.4% | 42.7% |

Then from the depth edge, adding at each step the input that lowered the loss most:

| form | log loss | a starter missing | five right | a starter missing |
|---|---:|---:|---:|---:|
| depth edge, one weight | 1.122 | 1.988 | 73.2% | 45.3% |
| + conflict | 1.111 | 1.973 | 72.9% | 46.1% |
| + start rate in like games | 1.105 | 1.970 | 73.0% | 45.6% |
| + lift | 1.102 | 1.963 | 72.9% | 45.6% |
| the depth edge with two weights, by whether both started the last game (chosen) | 1.096 | 1.949 | 73.5% | 47.3% |

- **Three factors in the edge.** Without `apart` the loss is 1.147 against 1.122: being kept apart carries the gain. Without
  `plays_more` it is the same when the edge stands alone (1.121) and 0.003 higher beside the other inputs. The edge is kept as
  the theory defines it.
- **The ten minutes** hardly matter: 1.121 with five and 1.123 with twenty.
- **Two weights.** With one weight the edge also counts against starters who relieve one another during games, and the unchanged
  five paid for it: 0.224 with the edge alone and 0.223 with all four inputs, against 0.219 without them. With one weight for two
  starters of the last game and one for any other pair, the four inputs give 0.210.

**What was left out**

- Mutual fill. Beside the depth edge alone it does not lower the loss (+0.0004), and beside the four chosen inputs it lowers it by
  0.0002: the edge contains it.
- A third weight for the edge (a starter and a reserve apart from two reserves) together with three weights for conflict: 1.094
  against 1.096, a gain of 0.002 for three more weights. It was not taken.

The numbers of the start rate in like games (eight core players, 0.98 a game, one game of prior weight) were set once and not searched.

The chosen form is in the package; `chart.fit(..., vacancy=..., pair=...)` fits any subset of its inputs. The forms that were not chosen
are not: the scripts that compared them are kept in `experiments/` and run against the package as it was before
(commit 7581c43).

### The chart of recent play: how well a player has played, returns, and the direction of the edge

Four ideas came from the author's observations and from the theory's open items:

- A reserve who plays well should start more often, and a starter who plays badly less often.
- A starter back from an absence usually starts at once, and sometimes comes off the bench for a game first.
- Only some players stand directly behind a missing starter.
- Whom a coach trusts shows in close games and against strong opponents.

Each idea became one or more candidate inputs, computed in scratch scripts from the hub's box scores and play-by-play. Each was added
alone to the chart of 20 December. The difference is in log loss over all openings, with its 90% interval from resampling games:

| added to the chart of 20 December | log loss | a starter missing | all there, five changed | five right | difference [90%] |
|---|---:|---:|---:|---:|---|
| nothing | 1.0957 | 1.9488 | 2.2902 | 73.5% | |
| game score per 36 minutes, long and short | 1.0870 | 1.9505 | 2.2637 | 73.5% | −0.0087 [−0.0121, −0.0055] |
| plus-minus per 48 minutes, long and short | 1.0838 | 1.9267 | 2.2707 | 73.4% | −0.0119 [−0.0159, −0.0080] |
| both: recent play | 1.0793 | 1.9325 | 2.2532 | 73.5% | −0.0163 [−0.0211, −0.0115] |
| first game back | 1.0888 | 1.9434 | 2.2690 | 73.7% | −0.0068 [−0.0099, −0.0037] |
| first game back, and four inputs for the games after it | 1.0908 | 1.9461 | 2.2778 | 73.5% | −0.0048 [−0.0080, −0.0015] |
| behind the missing | 1.0927 | 1.9394 | 2.2876 | 73.4% | −0.0029 [−0.0046, −0.0014] |
| behind the missing, reserves only | 1.0929 | 1.9397 | 2.2879 | 73.3% | −0.0028 [−0.0041, −0.0014] |
| behind the missing, log of the mean, reserves only | 1.0949 | 1.9469 | 2.2886 | 73.4% | −0.0008 [−0.0015, −0.0001] |
| time on court in close games | 1.0955 | 1.9485 | 2.2883 | 73.3% | −0.0001 [−0.0015, +0.0014] |
| minutes against strong opponents | 1.0956 | 1.9508 | 2.2876 | 73.6% | −0.0001 [−0.0006, +0.0005] |

Recent play lowered the loss most. Starting from it, each step added the candidate that lowered the loss most:

| form | log loss | a starter missing | all there, five changed | five right | less the chart of 20 December [90%] |
|---|---:|---:|---:|---:|---|
| recent play | 1.0793 | 1.9325 | 2.2532 | 73.5% | −0.0163 [−0.0211, −0.0115] |
| + first game back | 1.0733 | 1.9287 | 2.2335 | 73.8% | −0.0223 [−0.0281, −0.0168] |
| + behind the missing | 1.0709 | 1.9201 | 2.2316 | 73.9% | −0.0248 [−0.0306, −0.0193] |
| the same without the long game score (chosen) | 1.0708 | 1.9197 | 2.2321 | 73.8% | −0.0249 [−0.0307, −0.0194] |

With a starter missing, the chosen form lowers the loss by 0.0291 [0.0141, 0.0438]. Fitted to 2018-19 to 2022-23, its weights were:

- +0.49 for the game score;
- +0.28 and +0.39 for the long and short plus-minus;
- +1.09 for the first game back;
- +1.48 for behind the missing.

**What was left out**

- **The long game score.** Beside the short one its weight was small and negative (−0.14). Without it the loss is the same
  (−0.0001 [−0.0004, +0.0003]).
- **Recent play by role.** Separate weights for players who did and did not start the last game changed the loss by −0.0005
  [−0.0021, +0.0010] beside recent play. The short plus-minus counts more for a starter (+0.60) than for a reserve (+0.15). The split
  does not pay for its two extra weights.
- **The games after the first game back.**
  - The pattern: some regular starters come off the bench in their first game back. Take those who had started more than half of
    their games before the absence (2,747 first games back in 2018-19 to 2022-23). They started 79.5% of their first games back.
    Of those who came off the bench in the first, 29.8% started the second (460). Of those who still had not started, 15.3% started
    in the third to sixth game back (783). A game on the bench before starting again happens, but staying on the bench is more common.
  - The inputs: four described those games. They were the second game back after a first off the bench; the third to sixth game back
    without a start since; minutes since the return against minutes before; and what a stand-in may now give back.
  - The result: they did not help. With them the loss was 1.0908, against 1.0888 for the first game back alone. Beside the chosen
    form, the minutes and the give-back raise the loss by 0.0016 [0.0006, 0.0027].
  - What remains: on 2023-24 the charts give the second game back too much. The record is 27.6% (87 cases), the chart of 20
    December gives 35.5%, and the chosen form 32.5%.
- **Trust.** Three inputs:
  - the share of the team's close seconds a player was on court, less the player's share of minutes in those games (close is the
    last five minutes of the fourth quarter or of overtime, within five points);
  - the slope of the player's minutes on the opponent's strength;
  - that slope times tonight's opponent's strength.

  Beside the chosen form all three change the loss by −0.0001 [−0.0012, +0.0009], and the close seconds split by role by −0.0009
  [−0.0020, +0.0002]. Minutes and starts seem to carry what they say.
- **Other forms of behind the missing.** Counting reserves only gives the same loss as the sum over all players (1.0929 against
  1.0927), and it would leave out a starter who moves up. The log of the mean does worse (1.0949).

The constants of the new inputs (60 and 300 minutes, ten games and one game of prior weight) were set once and not searched. The
scripts that compared the forms are kept in `experiments/` (`recent_play_*`) and run against the package as it was
before these inputs entered it (commit f95b05a).

## Confirmation on 2024-25

Fitted to 2018-19 to 2023-24 and scored on the 2,460 openings of 2024-25:

| | plain | 19 December | 20 December | recent play |
|---|---:|---:|---:|---:|
| log loss, all | 1.479 | 1.375 | 1.284 | 1.249 |
| a starter missing (758) | 2.636 | 2.400 | 2.189 | 2.145 |
| all there, five changed (571) | 2.278 | 2.254 | 2.156 | 2.087 |
| all there, unchanged (1,131) | 0.301 | 0.245 | 0.236 | 0.225 |
| five right, all | 63.8% | 66.1% | 68.4% | 68.6% |
| one starter missing and the other four start (422): the place goes to the first choice | 46.0% | 54.5% | 58.5% | 58.5% |

Every interval below comes from resampling games: 2000 draws, seed 0, 90%.

The chart of recent play less the chart of 20 December:

| | log loss | five right |
|---|---|---|
| all | −0.035 [−0.041, −0.028] | +0.2 points [−0.3, +0.8] |
| a starter missing | −0.044 [−0.061, −0.027] | +0.3 points [−1.2, +1.6] |
| all there, five changed | −0.069 [−0.085, −0.052] | −0.4 points [−1.9, +1.1] |
| all there, unchanged | −0.011 [−0.015, −0.007] | +0.5 points [+0.1, +1.0] |

- **Where it gains.** The loss falls most when everyone is available and two or more players who had started this season are
  benched for others (2.286 to 2.136), and when one such player goes back into the five (1.706 to 1.651). The right five gets more
  probability, but it is seldom moved to the top: the most likely five is right about as often as before.
- **A regular starter's first game back.** Players who had started more than half of their games before the absence started 85.0% of
  809 first games back. The chart of 20 December gave them 76.0% on average, the chart of recent play 79.9%.
- **Calibration.** Players given 50% to 70% started 60.7% of the time (60.2% on average), and those given 2% to 10% 4.1% (4.6%). Those
  given 10% to 30% (17.6% on average) started 15.7%.

The form was fixed on 2023-24 before 2024-25 was scored, and it was scored once. 2024-25 has now confirmed three forms in turn. Each
was fixed before it was scored, but the season is no longer fresh for the next.

When these inputs entered the package, four things were checked:

- The package gives the same inputs as the scripts: plus-minus, the first game back and behind the missing exactly, the game score
  to 2e-4 (the package rounds the league's rate to 0.3708). It also gives the same weights and losses on both splits.
- Refitting the form of 20 December returns the stored weights of `2026-12-20_depth_edge` exactly.
- With the chart then in service (`2026-12-20_depth_edge`), the changed code writes the same tables as before, value for value, and the
  same `chart.json` byte for byte.
- With the chart of recent play, a reader that has only the stored tables recomputes the stored chances on 400 team-games of a
  trial build. The largest difference is 3e-15.

The chart of 20 December less the chart of 19 December:

| | log loss | five right |
|---|---|---|
| all | −0.092 [−0.107, −0.077] | +2.3 points [+1.5, +3.3] |
| a starter missing | −0.211 [−0.246, −0.176] | +5.4 points [+3.5, +7.4] |
| all there, five changed | −0.098 [−0.136, −0.061] | +2.6 points [+0.5, +4.8] |
| all there, unchanged | −0.009 [−0.016, −0.001] | +0.1 points [−0.6, +0.9] |

The form was fixed on 2023-24 before 2024-25 was scored, and it was scored once. The ideas come from notes of 2024 and 2025, some
written after that season: 2024-25 tests the form and the weights, not the ideas blind. The chances are calibrated: players given
50% to 70% started 62% of the time, those given 2% to 10% 4.3%; those given 10% to 30% (18% on average) started 15%.

When the inputs entered the package, three things were checked. The package gives the same figures as the scripts on both seasons.
Refitting the two earlier forms with the changed code returns the stored weights of `2026-12-19_plain` and `2026-12-19_replacement`
exactly. And with the chart of 19 December the changed code writes the same tables as before, value for value.

The chart of 19 December less the plain chart:

| | log loss | five right |
|---|---|---|
| all | −0.104 [−0.123, −0.085] | +2.3 points [+1.4, +3.1] |
| a starter missing | −0.236 [−0.288, −0.181] | +5.8 points [+3.4, +8.2] |
| all there, five changed | −0.024 [−0.055, +0.009] | +0.4 points [−1.6, +2.1] |
| all there, unchanged | −0.056 [−0.064, −0.049] | +0.9 points [+0.2, +1.6] |

For that chart 2024-25 was not used to choose the form, but an earlier study of the first replacement rate on that season is what
suggested the direction. Its chances were calibrated too: players given 50% to 70% started 63% of the time, those given 2% to 10% 4.6%.

## Who was available (21 December 2026)

**The error.** Until 21 December a player was out only if the official inactive list named them, or if the box score's note began
DND, NWT or INACTIVE. The box score also marks players `DNP - Injury/Illness`, and a few `DNP` for rest, a suspension, personal
reasons or a trade. Those players counted as available, as if the coach had chosen not to use them. In 2018-19 to 2023-24 these are 1,597
box score rows, 116 in 2024-25 and 113 in 2025-26. The rule changes who could play in 135 of the 2,460 openings of 2023-24 (5.5%) and
93 of 2024-25 (3.8%). Mostly it turns an injured starter into a benched one. In 2026-27 the box score marks injured players INACTIVE,
which was always counted out: there is one such row so far.

**The rule** (`games.rosters`, `dnp_reason_out`). A player with no minutes whose note begins DNP and does not name the coach's
decision is out. These are exactly the rows the hub's `game_roster_status` marks dnp with a stated reason other than the coach's
decision: 1,827 since 2018-19. Its 17 other dnp rows have no note and an unknown reason; they stay available, as before. Anyone who
played is available, whatever the note.

A chart keeps its rule in `chart.json` (`constants.dnp_reason_out`). A chart saved before 21 December has no such entry and counts
every DNP as available. The tables follow the chart: with the chart then in service (20 December) the code wrote the night's build value for value.
The plain form keeps the rule before, the rotation model's.

**Chosen on 2023-24** (fitted to 2018-19 to 2022-23; `experiments/availability.py select`):

| 2023-24 | as counted before | who could play corrected, same weights | refitted with the rule | refitted less same weights |
|---|---:|---:|---:|---|
| form of 20 December | 1.0957 | 0.9919 | 0.9735 | −0.018 [−0.022, −0.015] |
| recent play | 1.0708 | 0.9675 | 0.9487 | −0.019 [−0.023, −0.015] |

- **Most of the drop is measurement.** About 0.10 of the loss reported for 2023-24 came from the labels (0.055 on 2024-25, below).
  In the 135 openings the rule changes, the loss falls from 3.20 to 1.46 with the same weights (recent play).
- **The refit gains where the five is unchanged** (0.188 to 0.156 with recent play; 0.198 to 0.167 with the form of 20 December). The
  miscounted injuries had taught the chart that starters are benched more often than they are. Elsewhere it changes little: with
  a starter missing 1.836 to 1.828, and with all five there and the five changed 1.870 to 1.870.
- **Five right:** 73.8% as counted before, 75.0% corrected, 75.4% refitted (recent play).
- **The weights that move most** (recent play): `minutes_short_48` +7.51 to +9.34, `minutes_long_48` −2.37 to −3.31,
  `depth_edge_starters` −0.10 to −0.60, `first_game_back` +1.09 to +1.46, `depth_edge_other` −2.74 to −3.09, `start_short` +0.29 to
  −0.04. With the injured counted out, the chart leans more on recent minutes and the depth edge.

**Confirmed on 2024-25** (fitted to 2018-19 to 2023-24 by `scripts/fit.py`; `availability.py confirm`):

| 2024-25 | as counted before | corrected, same weights | refitted with the rule | refitted less same weights |
|---|---:|---:|---:|---|
| form of 20 December | 1.2836 | 1.2285 | 1.2208 | −0.008 [−0.012, −0.004] |
| recent play | 1.2490 | 1.1940 | 1.1833 | −0.011 [−0.015, −0.006] |

The refitted charts are `2026-12-21_depth_edge_availability` and `2026-12-21_recent_play_availability`.

- **The gain is smaller than on 2023-24, and comes from the unchanged fives alone.** For recent play, refitted less the same weights:
  with a starter missing +0.009, all five there and the five changed +0.009, unchanged −0.034. With the form of 20 December: +0.016,
  +0.011 and −0.033. On 2024-25 the refit gives up a little where the five changes, for more where it does not. On 2023-24 it gave up
  at most 0.004 there.
- **Five right** does not move: +0.0 points [−0.3, +0.4] (recent play), −0.1 [−0.4, +0.3] (form of 20 December).
- **Who could play corrected, every chart** (log loss; five right):

  | plain | 19 December | 20 December | recent play | 20 December, refitted | recent play, refitted |
  |---:|---:|---:|---:|---:|---:|
  | 1.427; 64.7% | 1.318; 67.2% | 1.229; 69.6% | 1.194; 69.8% | 1.221; 69.5% | **1.183**; 69.8% |

- **Recent play, refitted, less the chart of 20 December:** −0.045 [−0.053, −0.037], with both scored on who could play.
- **The earlier choices hold** with who could play corrected:
  - recent play less 20 December, both refitted: −0.037 [−0.045, −0.030], against −0.035 as counted before;
  - 20 December less 19 December: −0.090 [−0.105, −0.075], against −0.092;
  - 19 December less plain: −0.109 [−0.128, −0.091], against −0.104.

2024-25 has now confirmed three forms and this correction. The correction was fixed on 2023-24 before 2024-25 was scored.

Checked when the rule entered the package:

- With the rule before, the forms of `scripts/fit.py` return the stored weights of `2026-12-19_plain`, `2026-12-20_depth_edge` and
  `2026-12-20_recent_play` exactly, and their scores on 2024-25.
- `availability.py`, which uses the package's rule, gives the figures of the test that found the error to the last digit. That test
  relabelled the box score in a scratch copy.
- With the chart then in service (20 December), the changed code writes the tables of the night's build (`2026-12-20_38ee41a9f5af`) value for value,
  and the same `chart.json` byte for byte.

**The rotation model's count.** The rotation model's reader requires the spoke's available players in each game to be its own
(`spoke_chart.attach_history`). On 21 December the rotation model counted availability with the rule before. On 22 December its
session reported that it is moving to the corrected rule. The columns stay those of the form: `2026-12-21_depth_edge_availability`
writes the columns of the chart of 20 December, with other values. `2026-12-21_recent_play_availability` adds the columns of recent
play, which the hub declared on 22 December.

## Every remaining avenue (22 December 2026)

On 21 and 22 December every input not yet tried was tested against the chart of recent play with who could play corrected (the form of
`2026-12-21_recent_play_availability`). The split was the one above: fit to 2018-19 to 2022-23, score 2023-24, and score 2024-25 once to
confirm. The scripts import the package and do not change it. The form they chose was then put in the package and fitted as
`2026-12-22_last_game` (the end of this section).

Every difference below is in log loss on the 2,460 openings of 2023-24, with its 90% interval from resampling games (2000 draws, seed 0);
a negative difference is a gain. The base scores 0.9487: 1.8284 with a starter missing (682 openings), 1.8699 with all five there and the
five changed (472), and 0.1564 with the five unchanged (1,306). Its most likely five is right 75.4% of the time. The run names (F1, Q2,
J3, ...) are those of the scripts.

**Where the loss lies.** The loss of the five that started splits exactly in three (`changes.py`): how many of the last game's starters
who can play the coach leaves out, which of them, and who comes in. For the base these are 36%, 13% and 50% of the loss.

- With all five there the base gives 70.8% to keeping the five, and coaches kept it 73.0% of the time. With two starters missing it
  gives 15.4% to leaving out one more, and coaches did so 8.1% of the time (86 openings).
- With one starter missing and the other four starting again (442 openings), the form Q2 below names the player who took the place
  62.2% of the time. When it did not, that player had played fewer minutes than its choice (17.0 a game against 22.0, and fewer in
  71.9% of those openings), had started less often this season (12.9% against 27.2%), and was further from the missing starter's
  listed position (1.09 steps against 0.84). Coaches reach deeper on the bench than the chart expects.

**The screen.** Each signal was first added to the base with one weight of its own, the base's weights held fixed (`signals.py`).
These lowered the loss:

| signal | change [90%] |
|---|---|
| a reserve who started the last game's second half, and a starter who did not | −0.0117 [−0.0176, −0.0061] |
| the last game's minutes against the player's long average, starters and reserves | −0.0090 [−0.0122, −0.0058] |
| the last game's margin, for its starters | −0.0071 [−0.0116, −0.0025] |
| games won in a row, for the last game's starters | −0.0066 [−0.0090, −0.0039] |
| the five's height against that of the last game's five | −0.0041 [−0.0071, −0.0008] |
| starts in a row, for the last game's starters | −0.0030 [−0.0044, −0.0015] |
| the five's guards and bigs against the last five's | −0.0026 [−0.0049, −0.0004] |
| the five started earlier this season (log of the count) | −0.0025 [−0.0037, −0.0013] |
| the five keeps every starter of the last game who can play | −0.0018 [−0.0025, −0.0010] |
| a starter missing: the first reserve, times the team's habit of starting the first reserve | −0.0016 [−0.0028, −0.0005] |
| pairs of the five who started together this season | −0.0009 [−0.0014, −0.0004] |

The others moved the loss by 0.0012 or less, most with intervals across zero:
- other forms of the five's history: its share of the games all five could play (−0.0010 [−0.0018, −0.0001]), and the same for fives
  other than the last game's;
- two or more changes;
- who was on court at the end of the last game;
- the first reserve alone, or when the starter is out for rest or illness;
- the injury report's questionable, doubtful and probable;
- a loss, or losses in a row;
- the second of two games on consecutive nights (−0.0005 [−0.0009, −0.0000]);
- games in a row with the same five;
- the team's habit of keeping its five;
- late in the season, for any team or a losing one;
- young players;
- who started the last meeting with tonight's opponent;
- a lottery pick of the last two drafts.

Two signals made the loss worse, by +0.0014 [+0.0002, +0.0027] each: being listed available on the injury report, and being listed
after a return.

**Round 1: the last game.** The signals that helped became inputs of the chart, every weight fitted together as `chart.fit` does
(`fit.py`). For each available player, from the team's last game (the second half and the minutes from its last game whose rotation is
complete):

- `promoted_half`: did not start it, and was on court when its second half began;
- `pulled_half`: started it, and was not on court when its second half began;
- `minutes_starter`, `minutes_reserve`: its minutes less the player's long average, over ten, for those who did and did not start it;
- `margin_starter`: the team's margin in it, held to ±30, over ten, for those who started it;
- `streak_starter`: games won in a row, up to six, over three, for those who started it;
- `start_run`: log(1 + starts in a row, over the games the player could play), for those who started it.

And for each five:

- `height`: minus the square of the five's height less that of the last game's five with its missing starters (the scaled heights of
  the opponent terms, summed over the five); zero when the last five is not known;
- `makeup`: the same for its guards and for its bigs, added;
- `memory`: log(1 + the times this five started earlier this season).

The case columns and five right are differences from the base as well:

| run | added to the base | log loss | change [90%] | a starter missing | all there, five changed | unchanged | five right, points |
|---|---|---:|---|---:|---:|---:|---:|
| F1 | the second half | 0.9353 | −0.0134 [−0.0196, −0.0075] | −0.0268 | −0.0184 | −0.0047 | +0.37 |
| F2 | the minutes | 0.9404 | −0.0083 [−0.0130, −0.0036] | −0.0293 | −0.0044 | +0.0013 | +0.12 |
| F3 | the margin | 0.9404 | −0.0083 [−0.0129, −0.0036] | +0.0003 | −0.0388 | −0.0018 | −0.04 |
| F4 | the streak | 0.9420 | −0.0068 [−0.0100, −0.0035] | −0.0047 | −0.0250 | −0.0012 | +0.08 |
| F5 | starts in a row | 0.9383 | −0.0104 [−0.0144, −0.0063] | −0.0177 | −0.0180 | −0.0039 | +0.16 |
| F6 | the height | 0.9458 | −0.0029 [−0.0065, +0.0008] | −0.0076 | −0.0054 | +0.0004 | −0.08 |
| F7 | the make-up | 0.9475 | −0.0012 [−0.0038, +0.0013] | −0.0007 | −0.0045 | −0.0003 | −0.12 |
| F8 | all seven | 0.9095 | −0.0392 [−0.0490, −0.0293] | −0.0686 | −0.0806 | −0.0088 | +0.49 |
| F9 | all seven, and memory | 0.9066 | −0.0421 [−0.0520, −0.0321] | −0.0701 | −0.0835 | −0.0125 | +0.69 |
| F10 | all seven, and who was on court at the end | 0.9093 | −0.0394 [−0.0492, −0.0296] | −0.0692 | −0.0813 | −0.0087 | +0.49 |

Each of the seven, taken out of F8, raises the loss by:

| taken out | raises the loss by [90%] |
|---|---|
| starts in a row | 0.0094 [0.0051, 0.0135] |
| the second half | 0.0090 [0.0043, 0.0137] |
| the minutes | 0.0046 [0.0010, 0.0085] |
| the margin | 0.0020 [−0.0011, 0.0049] |
| the height | 0.0019 [−0.0008, 0.0044] |
| the streak | 0.0004 [0.0000, 0.0009] |
| the make-up | 0.0004 [−0.0012, 0.0023] |

- The streak and the make-up were left out. The other five (P1) lower the loss by 0.0383 [0.0287, 0.0480].
- Memory lowers it by a further 0.0029 [0.0014, 0.0045] (P2: 0.9075).
- Splitting the second half and the reserves' minutes by whether a place is open changes nothing (+0.0004 [−0.0000, +0.0009] beside P1).

**Round 2: the shape of the chart's own inputs.** The chart's inputs enter its score in straight lines. Squares, bends (max(0, x − k))
and products were added beside P1 and then beside P2:

| run | added | beside | change [90%] |
|---|---|---|---|
| N1 | squares of the start and minutes rates, long and short | P1 | −0.0014 [−0.0035, +0.0008] |
| N2 | started the last game, times the short start rate, the short minutes, the long start rate and this season's start rate | P1 | +0.0002 [−0.0020, +0.0023] |
| N3 | back from an absence, times the long start rate and the short minutes; new to the team, times the long minutes | P1 | −0.0111 [−0.0157, −0.0066] |
| N4 | bends in the long start rate (at log-odds −2, 0 and 2) and in the long minutes (at 12 and 24 a game) | P1 | −0.0102 [−0.0147, −0.0057] |
| Q1 | the products of N3 | P2 | −0.0109 [−0.0154, −0.0063] |
| Q2 | the products of N3 and the bends of N4 | P2 | −0.0183 [−0.0241, −0.0125] |
| Q3 | Q2's, and bends in the short start rate (0.3, 0.7), the short minutes (12, 24) and this season's start rate (0.3, 0.7) | P2 | −0.0211 [−0.0274, −0.0147] |
| Q4 | Q2's, and six more products with a return or a new team | P2 | −0.0211 [−0.0273, −0.0150] |
| Q5 | Q2's, and those of Q3 and Q4 | P2 | −0.0242 [−0.0307, −0.0176] |

- **Q2 was kept** (0.8891). In it:
  - a player back from an absence is judged more by the short minutes (+6.3 on the product);
  - a player new to the team is judged more by the long minutes (+5.2);
  - the long start rate counts more above log-odds 2 (+1.6 on the bend);
  - the long minutes count more above 24 a game (+2.4 on the bend).
- **Q3 to Q5** gain 0.003 to 0.006 more, for six to twelve more weights. Several of those weights are large and of opposite sign, so
  they trade off against each other. In Q5: −6.8 on the bend in the short minutes at 12, −7.8 on a new player's short minutes, and
  +11.0 on a new player's long minutes. They were tried again at the end (Z1, Z2).
- **N4** stopped at the solver's 500 steps before it converged. Q2 converged.

**Round 3: everything else, beside Q2.** Each run started from Q2's weights. The hub has no coach of a past game (below), so the
habits (H1 to H4, C2) are the team's own, learned from its earlier games. They fade by 0.9 a game, are pulled toward the league's by
three games, and carry half their weight into a new season.
- H1 tests the author's observation that some coaches start a player who seldom plays when a starter is out, to keep the second unit
  together (the theory's open item).
- H2 and H3 test that some coaches play fewer players, or longer stints.

| run | added to Q2 | change [90%] |
|---|---|---|
| K1 | pairs of the five who both started the last game | −0.0013 [−0.0029, +0.0004] |
| K2 | the five keeps every starter of the last game who can play | −0.0011 [−0.0023, +0.0000] |
| K3 | the five leaves out two or more of them | −0.0008 [−0.0017, +0.0001] |
| K4 | K1, and K1 again when a starter is missing | −0.0015 [−0.0032, +0.0002] |
| L1 | the last game's game score less what the short rate gives for its minutes, starters and reserves | −0.0017 [−0.0032, −0.0001] |
| L2 | the last game's plus-minus, starters and reserves | −0.0003 [−0.0015, +0.0009] |
| L3 | both | −0.0019 [−0.0038, −0.0001] |
| H1 | the team's habit, a starter missing, of starting its first reserve, one third or deeper on the bench, or one lower on it | −0.0011 [−0.0023, +0.0000] |
| H2 | how many players the team gives ten minutes or more, against the league, times the start and minutes rates and the last game's start | −0.0005 [−0.0013, +0.0002] |
| H3 | the team's mean stint and its starters' share of minutes, against the league, times the same | +0.0004 [−0.0001, +0.0010] |
| H4 | all three | −0.0013 [−0.0029, +0.0002] |
| C1 | the five's make-up: eleven classes by its guards (G, G-F) and bigs (F-C, C); the base is two guards and one big | −0.0032 [−0.0054, −0.0009] |
| C2 | the team's habit of starting guards and bigs | +0.0010 [−0.0017, +0.0038] |
| C3 | both | −0.0051 [−0.0090, −0.0014] |
| M1 | pairs that started together this season, in place of memory | +0.0026 [+0.0011, +0.0040] |
| M2 | the same, beside memory | +0.0003 [−0.0001, +0.0007] |
| W1, W2 | older seasons weighted 0.8 or 0.6 a season | +0.0000 [−0.0011, +0.0011]; +0.0015 [−0.0008, +0.0038] |
| R1, R2 | a ridge of 3 or 30 in place of 0.01 | +0.0053 [+0.0028, +0.0077]; +0.0217 [+0.0164, +0.0273] |

- **The make-up classes (C1) were kept.** Beside them the team's habit of guards and bigs lowers the loss by a further 0.0019
  [−0.0052, +0.0012], all of it where the five changes with everyone there, and five right falls by 0.37 points. It was left out with
  the other habits.
- **The last game's game score (L1) was left out.** It lowers the loss a little, but its weight for reserves is negative (−0.18): a
  reserve who played well would start less often, against what recent play says.

**Round 4: the fixed numbers.** Each was changed alone: the games were walked again, the openings remade, and Q2's inputs refitted from
Q2's weights (`tune.py`). Intervals are given where the change reached 0.0005:

| fixed number | in the package | tried: change [90%] |
|---|---|---|
| time constant of the short averages, games (`history.TAU_SHORT`) | 5 | 2: −0.0037 [−0.0067, −0.0007]; 3: −0.0031 [−0.0049, −0.0014]; 8: +0.0040 [+0.0025, +0.0055] |
| time constant of the long averages, games (`TAU_LONG`) | 25 | 15: +0.0002; 40: +0.0002 |
| prior weight of a player's averages, games (`history.PRIOR_GAMES`) | 3 | 0.5: −0.0006 [−0.0023, +0.0011]; 1: −0.0009 [−0.0022, +0.0003]; 8: +0.0097 [+0.0066, +0.0129] |
| slow fade of the pair counts (`SLOW`, for the pair counts only) | 0.97 | 0.93: −0.0025 [−0.0043, −0.0007]; 0.95: −0.0012 [−0.0022, −0.0002]; 0.985: +0.0010 [−0.0000, +0.0020] |
| fast fade of the pair counts (`FAST`) | 0.90 | 0.85: +0.0001; 0.94: +0.0008 [−0.0005, +0.0022] |
| pair counts carried into a new season (`PAIR_SEASON`) | 0.5 | 0.25: −0.0000; 0.8: +0.0004 |
| closeness of two listed positions, per step (`NEAR_STEP`) | 0.7 | 0.2: −0.0027 [−0.0049, −0.0005]; 0.4: −0.0021 [−0.0032, −0.0011]; 1.2: +0.0031 [+0.0020, +0.0043] |
| prior minutes of the game score rate (`GAME_SCORE_MINUTES`) | 60 | 25: +0.0000; 150: −0.0001 |
| prior minutes of the plus-minus rate (`PLUS_MINUS_MINUTES`) | 300 | 120: −0.0000; 750: −0.0001 |
| prior openings of a fill rate (`PRIOR_OPENINGS`) | 3 | 1: +0.0004; 8: +0.0001 |
| prior games of the start rates with and without a player (`replacement.PRIOR_GAMES`) | 3 | 0.5: −0.0011 [−0.0020, −0.0001]; 1: −0.0009 [−0.0015, −0.0003]; 8: +0.0012 [+0.0006, +0.0017] |
| seconds added to the time a pair could have shared (`APART_S`) | 600 | 150: −0.0032 [−0.0047, −0.0016]; 300: −0.0016 [−0.0024, −0.0008]; 1200: +0.0018 [+0.0009, +0.0027] |
| core players of the like games (`CORE`) | 8 | 6: −0.0006 [−0.0020, +0.0007]; 10: +0.0002 |
| fade of the like games (`CONTEXT_FADE`) | 0.98 | 0.95: −0.0004; 1: +0.0001 |
| prior of the like games (`CONTEXT_PRIOR`) | 1 | 0.3: −0.0003; 3: +0.0005 [−0.0001, +0.0011] |
| games before an absence (`BACK_GAMES`) | 10 | 3: −0.0020 [−0.0036, −0.0003]; 5: −0.0011 [−0.0021, −0.0002]; 20: +0.0002 |
| prior of the first game back (`BACK_PRIOR`) | 1 | 0.3: +0.0000; 3: −0.0000 |

Then together, beside Q2:

| run | short averages | closeness | seconds | slow fade | games before an absence | player prior | prior with and without | like-games fade | change [90%] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| J1 | 3 | 0.4 | 300 | 0.95 | 5 | 1 | 1 | 0.95 | −0.0100 [−0.0131, −0.0071] |
| J2 | 2 | 0.4 | 150 | 0.95 | 3 | 1 | 0.5 | 0.95 | −0.0122 [−0.0163, −0.0081] |
| J3 | 2 | 0.2 | 150 | 0.93 | 3 | 1 | 0.5 | 0.95 | −0.0138 [−0.0186, −0.0093] |

- **J3 was kept** (0.8753).
- **A step further** (J4: 1.5, 0.1, 75, 0.90, 2, 1, 0.25, 0.95) gains −0.0014 [−0.0032, +0.0004] beside J3, and fits the earlier
  seasons worse (+0.0008 in the penalised loss).
- **J3 with short averages of 1.5** (J5) changes the loss by +0.0005 [−0.0003, +0.0012].
- **Chosen on 2023-24 alone.** Some of these numbers lower the loss on 2023-24 while the fit to the earlier seasons gets a little worse:
  the closeness at 0.2 (+0.0006), the slow fade at 0.93 (+0.0002). They were picked among some fifty runs, so the gain on 2023-24 is
  biased upward, and 2024-25 gives the fair measure.

**The chosen form (Z3)**: Q2's inputs, the make-up classes of C1, and the fixed numbers of J3. Beside it, Q5's inputs with J3's numbers
(Z1), and with the classes as well (Z2). Against the base:

| run | log loss | change [90%] | a starter missing | all there, five changed | unchanged | five right, points |
|---|---:|---|---:|---:|---:|---:|
| Z3, chosen | 0.8712 | −0.0776 [−0.0900, −0.0649] | −0.1455 | −0.1364 | −0.0208 | +1.42 |
| Z1 | 0.8739 | −0.0748 [−0.0871, −0.0624] | −0.1468 | −0.1185 | −0.0215 | +1.10 |
| Z2 | 0.8695 | −0.0792 [−0.0917, −0.0665] | −0.1530 | −0.1315 | −0.0218 | +1.26 |

Against Z3, Z2 changes the loss by −0.0017 [−0.0042, +0.0009] for twelve more weights, so Z3 was chosen. Z3 lowers the loss by 0.0041
[0.0018, 0.0066] against J3 (the same without the classes), and by 0.0180 [0.0130, 0.0235] against Q2.

Where Z3 gains most on the base:

| openings | base | Z3 |
|---|---:|---:|
| a team's first ten games | 0.986 | 0.870 |
| a starter back from an absence (543) | 1.419 | 1.285 |
| a starter new to the team (23) | 3.351 | 2.764 |
| one starter of the last game missing (560) | 1.684 | 1.527 |

Its weights for the last game, fitted to 2018-19 to 2022-23:

| input | weight |
|---|---:|
| a reserve who started the second half (`promoted_half`) | +0.95: the odds of every five with them 2.6 times |
| a starter who did not (`pulled_half`) | −1.06: 0.35 times |
| ten minutes above the long average, starter | +0.35 |
| ten minutes above the long average, reserve | +0.19 |
| ten points of the last margin, for its starters | +0.28 |
| starts in a row, on the log scale | +0.43 |

The five's memory weighs +0.13 on the log scale, and its height +0.09 on the square.

**Confirmed on 2024-25.** Fitted to 2018-19 to 2023-24 (`confirm.py`, `confirm_compare.py`). Before 2024-25 was scored, the script
reproduced two figures:
- Z3 on 2023-24: 0.871155, one step from its weights;
- the corrected chart of recent play on 2024-25: 1.183275, as `scripts/fit.py` fitted it.

The season was then scored once:

| 2024-25 | corrected recent play | chosen form | change [90%] |
|---|---:|---:|---|
| log loss, all (2,460) | 1.1833 | 1.1016 | −0.0817 [−0.0966, −0.0674] |
| a starter missing (777) | 2.0988 | 1.9569 | −0.1419 |
| all there, five changed (552) | 1.9545 | 1.8300 | −0.1245 |
| all there, unchanged (1,131) | 0.1779 | 0.1585 | −0.0194 |
| five right | 69.8% | 70.8% | +1.1 points [+0.3, +1.8] |
| geometric-mean chance of the five that started | 30.6% | 33.2% | |

- **The gain holds** on the season not used to choose the form: 0.082 there, against 0.078 on 2023-24.
- **The case counts differ** from the earlier tables (758, 571 and 1,131): with who could play corrected, 19 openings move from all
  there to a starter missing.

Every chart on 2024-25, with who could play corrected (log loss; five right):

| plain | 19 December | 20 December | recent play | recent play, refitted with the rule | chosen form |
|---:|---:|---:|---:|---:|---:|
| 1.427; 64.7% | 1.318; 67.2% | 1.229; 69.6% | 1.194; 69.8% | 1.183; 69.8% | **1.102**; 70.8% |

2024-25 has now confirmed four forms and the correction of who could play. Each was fixed before it was scored. 2025-26 has not been
scored.

**Left out**, with the figures above:
- **Round 1:** the streak and the make-up against the last five, who was on court at the end of the last game, and the splits by an
  open place.
- **Round 2:** the squares, the products with the last game's start, and twelve more bends and products (Q5, and Z2 against Z3).
- **Round 3:** terms for how many starters the coach changes, the last game's own game score and plus-minus, the team's habits, and
  pairs that started together. Also older seasons weighted less, and a stronger ridge.
- **Round 4:** the other fixed numbers stay; at the values tried they gained 0.0006 or less.

**Coaches, the pregame lineups and the availability spoke.**

- **Coaches.** The author asked whether the coach, and how deep a coach goes, should enter the chart. The hub was asked whether
  nba_api gives the coach of each past game.
  - It does not. Its team roster lists, for a past season, a staff from a later date. In the hub's examples, New York 2019-20 and
    Cleveland 2018-19 list the next season's coach.
  - No endpoint gives the coach of a game.
  - From 2026-27 the hub's nightly run keeps the staff, so changes can be seen from now on. A dated record of the past would need a
    new table in the hub.

  The team's own habits stood in for the coach (round 3) and did not help.
- **Pregame lineups.** The hub's `lineups_pregame` holds snapshots taken before the game only from 19 December 2026. Earlier rows were
  filled in afterwards and cannot serve as forecasts. In the 28 team-games of 19 and 20 December:
  - the first expected five came about nine hours before tip-off and was the five that started half of the time (4.39 of its five
    started, on average);
  - it changed 0.75 times a game;
  - the inactive list was confirmed about 55 minutes before tip-off;
  - the starters were confirmed about 20 minutes before (15 to 75), and were then right every time (24 team-games).

  It cannot enter the chart's fit: no season before 2026-27 has it. It is for a reader on the night. The confirmed inactive list says
  who is available, and once the starters are confirmed the chart is not needed for that game.
- **The availability spoke** (`player_availability`) classifies the games a player has already missed. It does not say before a game
  who will be available, so it cannot yet supply that night's availability.

**In the package (22 December 2026).** The chosen form is `scripts/fit.py`'s default form, `last_game`, fitted as
`2026-12-22_last_game` and put in service the same day, on the user's decision.
- **The last game's inputs** are features of the walk (`history.py`), stored in `history` and `current`: `promoted_half`,
  `pulled_half`, `minutes_starter`, `minutes_reserve`, `margin_starter` and `start_run`, before the tenths, the bound and the
  logarithm. The second half and the minutes come from the stints the spoke already reads. The margin comes from `HOME_PTS` and
  `AWAY_PTS` of `games`, a new read declared in `spoke.toml`.
- **The shapes** are made from stored features (`chart.priority_inputs`): 28 priority inputs in all.
- **The terms of the whole five** (`chart.five_inputs`, under `five` in `chart.json`) have no column. A reader computes them from
  `position`, `height_in`, `prev_started` and the fives that started the team's earlier rows of the season.
- **Each chart keeps its own numbers** under `constants`, those of `history.py` as well as of `replacement.py`, and the code computes a
  chart's inputs with them. A chart lacking a number was fitted with the code's value. `Chart.load` refuses a number the code does not
  know, and another value of one that describes the data (`replacement.FIXED`).
- From zero the solver needs more than 500 steps, so the form is allowed 20,000. It converged in 681.

The checks, all passed:

| check | result |
|---|---|
| 2024-25, fitted to 2018-19 to 2023-24 (`scripts/fit.py`) | 1.1016, five right 70.8%, each case as the search's to the fourth decimal; weights within 0.0005 of the search's |
| 2023-24, fitted to 2018-19 to 2022-23 | 0.871155, five right 76.83%, as the search |
| the six stored charts, refitted with the code | the same weights, to the last digit |
| the chart then in service (20 December), the nightly build | the same tables, value for value, as the build of 21 December |
| a build with `2026-12-22_last_game`, in scratch | complete; the chances of each team-game add up to five; 1,827 rows change from available to out |

**The promotion** (22 December 2026, the user's decision). Before it:
- the recent-play sums skip a box line whose minutes are outside 0 to 70 (`games.MAX_MINUTES`, promised to the hub on 20
  December). None of the 257,756 lines the spoke reads is, so no table changed;
- the hub declared the new columns of `history` and `current`, optional so that a build after a rollback still imports. Its own
  schema check passes on a build with the chart;
- the rotation model's session reported that its reader computes the shapes, the terms of the five and the inputs with the
  chart's numbers, and reproduces a trial build's chances to 1e-14. Its release in service, fitted on `2026-12-20_depth_edge`,
  refuses the builds of this chart until its law is refitted on the first one the hub stores.

After it, the nightly run, made in scratch as the hub runs it, wrote the trial build's tables value for value. Rollback:
`scripts/promote.py 2026-12-20_depth_edge "<reason>"`, only on the user's word.

The scripts are kept in `experiments/avenues/`. `rounds.sh` runs them in order, with the run names of the tables. They run against the
package as it stood during the search: commit 539151c with the availability rule of 21 December (`experiments/package_21_december.patch`).

## Who comes in during a game (23 December 2026)

The chart says who starts. The other half of the graph is who comes in when a starter goes out, given who started and who is
available: P(j comes in | i started, j did not, a set S with i in it leaves the court, A). The fill rates count it edge by edge; the
entry law (`entry.py`, the specification's "Who comes in during a game") weighs the edges against one another, against the bench
player's own record and against who stays on court.

**Events.** Every time in regulation that at least one starter leaves the court for the first time, with five on court before and
after, as many coming in as leaving, all of them from the bench (available, did not start, not on court), and a bench of at most 13.
There are 37,234 in 2018-19 to 2023-24 and 6,032 in 2024-25. Left out over the seven seasons: 11,901 in which a starter came back in
or a player who was not available came in, and 5,071 changes as a period began (the starter's exit still counts as the first).

**Forms, on the 6,062 events of 2023-24** (fitted to 2018-19 to 2022-23):

| form | log loss | set right |
|---|---:|---:|
| the counted graph: the fill rates, shared out over the bench | 1.1885 | 65.8% |
| fill alone, its weight fitted (+1.51) | 1.1084 | 65.8% |
| the graph: fill, near, apart, plays less, edge | 1.0506 | 66.8% |
| all thirteen inputs: the graph, who stays on court, the bench player's own record | 0.9066 | 69.9% |

All thirteen against the counted graph: −0.282 [−0.293, −0.270], from 2,000 resamples of team-games.

**Confirmation on 2024-25** (fitted to 2018-19 to 2023-24): 0.9452 against 1.2367, −0.292 [−0.303, −0.280]; the set that came in is
the most likely one 66.7% of the time, against 61.3%. The geometric-mean chance of the set that came in rises from 29.0% to 38.9%.
`scripts/fit_entry.py` gives both figures and stored the second fit as `2026-12-23_entry`.

**What carries it.** The depth edge from the starter who leaves (+3.58) and the bench player's minutes in the last two games
(+3.73 per 48 minutes): coaches send in the player directly behind, and whoever has been playing. The fill rate (+0.64) and closeness of
position (+0.43) still count beside them. Who stays on court matters: lift +0.31, conflict −0.66, and a second big is less likely to
come in while bigs stay (−0.36).

**Against ESPN's charts of 22 December 2026** (no outcomes; the weights fitted to 2022-23; `experiments/entry_law.py`). With ESPN's five
on court and ESPN's availability, ESPN's next player at the position is the law's first choice for 40% of 149 starters and among its
first two for 73%; the counted graph's first choice is ESPN's for 45%. ESPN lists players by position, not by who comes in first, so
this describes the two; it does not score either.

**In service since 23 December 2026.** `scripts/fit_entry.py` fits and stores a version under `artifacts/entry/`, and
`scripts/promote.py --entry` puts one in service beside the chart whose numbers it was counted with. Only then does the nightly add
`entries.parquet`, `history_replacements.parquet`, `history_own.parquet` and `entry.json` (below). `2026-12-23_entry` went in service on
the user's decision of 23 December 2026, for the rotation model's in-game step, which reads the law's scores before every played game.
A trial build in scratch with it in service wrote the other four tables of the hub's build of 23 December value for value. It also wrote
`entries` with 8,738 rows, in which the chances of each of the 150 starters add up to one. The two in-game tables had 2,939,362 and
250,453 rows, equal value for value to the tables the rotation model had measured on. The hub declared the three tables before the law
was put in service.

## Every change (24 December 2026)

The every-change law (`change.py`, the specification's "Every change: a law fitted beside it") extends the entry law to every change
in regulation, with the game's state and fouls, and copies of every weight for first exits, period starts, bench-only and mixed changes.
`docs/single_entry_law_plan.md` records every form tried, the pass marks fixed before scoring and the diagnosis that led to this form.
`scripts/fit_change.py` stored it as `2026-12-24_every_change`, not in service. Its events are those of the scratch confirmation, value
for value (checked on 2018-19's 46,429), and its scores the same: 1.389 on 2023-24, 1.412 on 2024-25 (0.942 on first exits, against
0.945 for the entry law). Refitted from the same events, a few weights of inputs that move together (the first-exit copies of rest,
has played and starter late in the game) moved by up to 0.30; the chances on the parity changes moved by at most 0.003.

## The score in the every-change law (25 December 2026)

The every-change law missed late re-entries (bench for bench +0.027, starter for starter +0.020 against the reference on 2024-25), so
the score margin was tried. Five forms were fitted to 2018-19 to 2022-23 on the same events and scored on 2023-24, under a rule fixed
before scoring (`docs/single_entry_law_plan.md`, step 9). The rule chose G4: four inputs of the margin before the change (its size for
starters, its size late in the game for starters and by usual minutes, and a close fourth quarter for starters), 1.389 → 1.339. Which
team leads added nothing. `scripts/fit_change.py 2026-12-25_margin --against 2026-12-24_every_change` stored it, not in service: its
2023-24 score equals the experiment's (1.3390), and on 2024-25 it scores 1.3612 against 1.4119, −0.051 [−0.055, −0.047], with first
exits unchanged (−0.0002 [−0.0006, +0.0002]); every group by who left is better. The margin comes from the running score of the
hub's play-by-play (`hub.scores`, `change.margins`). The new inputs go at the end of `change.BASE`; `Change.load` reads the earlier
version with zero weight on them, and its parity file still holds exactly.

## Players who come in together (25 December 2026)

A set's score was the sum of its players' scores, so the law had nothing to say about two players coming in together; a scan of the
literature on choosing sets put pair terms first. Four forms were fitted to 2018-19 to 2022-23 and scored on 2023-24 against G4
refitted (1.3390), under the rule of the score's step (`docs/single_entry_law_plan.md`, step 10). The pair inputs are the entry
law's stay inputs taken between the two who come in (`lift`, `conflict`, `bigs`, `guards`), with and without regime copies, and
whether the two last left the court at the same second. The rule chose P2, the four with copies: 1.3078, −0.031 [−0.034, −0.029];
the fifth input added less than 0.001. The gain is all where two or more come in (two −0.046, three or more −0.23).
`scripts/fit_change.py 2026-12-25_together --against 2026-12-25_margin` stored it, not in service: its 2023-24 score equals the
experiment's (1.3078), and on 2024-25 it scores 1.3286 against 1.3612, −0.033 [−0.035, −0.030], every group by who left better,
first exits included (−0.017 [−0.020, −0.013]). Two who share the floor come in together more readily; two of the same spot, and
two bigs, less readily. The 20 pair weights follow the players' 140 (`change.TOGETHER`); chances are computed over every set.

## A starter on the bench (26 December 2026)

In the rotation model's in-game step the pairs version was a little worse than the score version where one player comes in
(+0.0043). Holding those changes at the score version's weights was no better on 2023-24 (`docs/literature_ideas.md`, 1a): the one
set of player weights traded a starter coming back for a bench player (worse) against a bench player for a bench player (better).
Whether a bench player started the game is known before the change, so the 28 weights got a copy for starters. Three forms were
fitted to 2018-19 to 2022-23 and scored on 2023-24 against the pairs form (1.3078), with a rule written down first: the copy at
every change (B1), only where bench players alone left (B2), both (B3). All passed; B1 was chosen, 1.2908, −0.017 [−0.019, −0.015]
(B3 within 0.001, not converged). Every kind of change gained. `scripts/fit_change.py 2026-12-26_starter_copy --against
2026-12-25_together` stored it, not in service: its 2023-24 score equals the experiment's, and on 2024-25 it scores 1.3151
against 1.3286, −0.014 [−0.015, −0.012], first exits −0.007 [−0.009, −0.006]. The largest copy weight is rest (+3.8): a starter
comes back on his own clock. The 28 weights follow the pairs' 20 (`change.STARTER`, 188 in all); the solver's step limit is
now 2,000, as the first fit took 973.

## A player's standing, given who is available (22 and 23 December 2026)

The chart conditions on who is available, but it also leans on the team's last game. On 21 December Cameron Boozer came back from an
absence and came off the bench. Before the next game the chart gave him 0.06 to start, though he had started 16 of the 17 games he was
available for, and by the chart's own measures of play he is Memphis's best player. The aim is to learn how a player's chance to start
depends on who is available. Two ways of leaning on a player's standing instead of the last game were tried. Each was chosen on 2023-24,
fitted to 2018-19 to 2022-23, against the form in service, which scores 0.8712 there.

**The settled five** (`experiments/settled_five.py`). In place of the last game's starters, the five listed players with the highest
long start rates, available or not, anchor the vacancy inputs, the pairs and the five. S1 keeps only inputs of standing (long start
rate and minutes with their shapes, share played, season start share, game score, long plus-minus, new team); S2 adds the short start
rate, minutes and plus-minus.

| form | log loss | five right | availability changed (1,575) | unchanged (885) | ESPN's five, of 30 | Boozer: ESPN's availability, everyone |
|---|---:|---:|---:|---:|---:|---|
| the form in service | **0.8712** | 76.8% | 1.1282 | 0.4136 | 22 | 0.068, 0.176 |
| S2 | 0.9656 | 73.4% | 1.2244 | 0.5052 | 19 | 0.179, 0.314 |
| S1 | 1.1001 | 71.6% | 1.3676 | 0.6240 | 19 | 0.384, 0.833 |

**Standing learned from the team's own games** (`experiments/standing.py`). The theory's θ_i, learned before every game: each
player of a team-season gets a number b_i that maximises Σ_h φ^(t−1−h) log P(S_h | A_h; u_h + Z b) − λ/2 |b|² over the season's earlier
complete games h. Here u_h is a shared law's log chance of every five of game h's available players, and the law before game t adds b.
A bench game is then one game among the earlier ones, and starts made while a regular was out are explained by the absence. Three
shared laws were tried: P-a, strength only (long minutes and their shapes, share played, game score, long plus-minus, new team, back
from an absence); P-b, P-a and the long and season start rates; P-c, the form in service. P-a and P-b have no vacancy input and nothing
of the last game. Each was tried with λ of 0.1, 0.3, 1 and 3, and φ of 0.85, 0.95 and 1:

| shared law | alone | with b, best | λ, φ | against the form in service [90%] |
|---|---:|---:|---|---|
| P-a | 1.3696 | 1.0006 | 0.3, 0.85 | +0.129 [+0.109, +0.151] |
| P-b | 1.2473 | 0.9864 | 0.3, 0.85 | +0.115 [+0.095, +0.136] |
| P-c (in service) | 0.8712 | **0.8588** | 3, 1 | −0.012 [−0.018, −0.006] |

Learned from the team's own games, a player's standing is far worse at saying who starts next than the chart (0.99 against 0.87),
and the best recency was the strongest tried (φ = 0.85). On top of the chart in service it gained 0.012 on 2023-24. Confirmed once on
2024-25 (fitted to 2018-19 to 2023-24), it did not hold: 1.1006 against 1.1016, −0.001 [−0.007, +0.005], the five right 71.4% against
70.8%. Boozer's number was +0.08, and his chance stayed at 0.05 (0.14 with everyone available).

**What it says.** For the next game, the last games say more than a season's standing does. The chart's inputs already hold the
standing: what the team's own games add to them is not confirmed. The settled law does give the depth chart of a team at rest (S1 gives
Boozer 0.83 with everyone available), but it is a worse forecast of the next game, by 0.23 on 2023-24. Neither was kept.

**How much better, 19 to 23 December 2026.** Every stored chart scored on the same 2,460 openings of 2024-25, who could play counted
as corrected on 21 December, each chart with its own numbers (`experiments/score_all_versions.py`; differences against the chart before,
[90%] from 2,000 resamples of games):

| chart | log loss | change [90%] | five right | geometric-mean chance of the five that started |
|---|---:|---|---:|---:|
| plain (the rotation model's, December 2026) | 1.4272 | | 64.7% | 24.0% |
| 19 December: recent minutes, the replacement history | 1.3182 | −0.109 [−0.128, −0.091] | 67.2% | 26.8% |
| 20 December: the pair's own history, like games | 1.2285 | −0.090 [−0.105, −0.075] | 69.6% | 29.3% |
| recent play | 1.1940 | −0.035 [−0.041, −0.028] | 69.8% | 30.3% |
| recent play, refitted with who could play corrected | 1.1833 | −0.011 | 69.8% | 30.6% |
| 22 December, in service 22 to 28 December | **1.1016** | −0.082 [−0.097, −0.067] | 70.8% | 33.2% |

From plain to the chart in service: −0.326 [−0.354, −0.298], and the five right +6.1 points [+5.0, +7.3]. With a starter of the last
game missing (777 openings) the loss falls from 2.569 to 1.957, the five is right 45.8% of the time against 32.8%, and the chance of the
five that started nearly doubles (7.7% to 14.1%). With all five there and the five changed (552): 2.148 to 1.830, 44.4% to 50.9%. With
the five unchanged (1,131): 0.291 to 0.159, 96.5% to 97.7%.

## Outputs

One directory per build, `<last game date>_<hash of inputs, weights and code>`, in the hub's handoff folder.

| file | key | holds |
|---|---|---|
| `history.parquet` | game_id, team_id, person_id | what was known before every game since 2018-19, the vacancy inputs, `p_start` for the players who were available, and who started |
| `history_pairs.parquet` | game_id, team_id, person_id_a, person_id_b | the four pair inputs (`depth_edge_starters`, `depth_edge_other`, `conflict`, `lift`) of every pair of available players, before the game; `person_id_a` is the smaller id |
| `current.parquet` | team_id, person_id | the same as `history` before each team's next game: `p_start` with the last game's available players, `p_start_all_available` with the whole list |
| `replacements.parquet` | team_id, out_person_id, in_person_id | `fill`, `starts_without`, `starts_gained`, `plays_more`, `depth_edge`, `conflict`, `lift`, the sums behind them, and j's chance to start with and without i |
| `chart.json` | | the weights, the fixed numbers of the formulas, and who counted as available (`constants`) |

In `current` and `replacements` the opponent's terms are left out.

With an entry law in service (`scripts/promote.py --entry`), each build adds `entries.parquet`, one row per team and ordered pair
(out, in) before the team's next game: the entry law's inputs, the three parts of the score and the chance that `in` comes in when `out`
leaves the most likely starting five (`p_enter`), and `entry.json`, its weights and numbers. `tables.entries_table` defines the columns.
It also adds the law's scores before every played game, for a reader who replays who comes in during it (`tables.in_game_tables`):

| file | key | holds |
|---|---|---|
| `history_replacements.parquet` | game_id, team_id, out_person_id, in_person_id | for every ordered pair of available players: `leave_score` and `stay_score`, and `fill`, `plays_more`, `apart`, `depth_edge_directed`, `fills`, `openings` (float32) |
| `history_own.parquet` | game_id, team_id, person_id | for every available player: `own_score` |

With the five on court C and the players Out leaving it, s_in = Σ over Out of `leave_score`(out, in) + Σ over C − Out of
`stay_score`(c, in) + `own_score`(in), as in `entries`. The two make a build about 187 MB, against 73 MB without them.

The files follow the chart. With a chart fitted before an input existed, a build is what that chart wrote then:

- With `2026-12-19_replacement` in service there is no `history_pairs.parquet`, no `starts_like_context`, and no `depth_edge`,
  `conflict` or `lift`.
- With `2026-12-20_depth_edge` in service (20 to 22 December) there is no `game_score_short`, `plus_minus_long` or
  `plus_minus_short` (in `history` and `current`). There is also no `first_game_back` or `behind_missing` (in `history`).
- Who was available follows the chart as well. With a chart whose `dnp_reason_out` is true, a DNP for a reason other than the coach's
  decision is out in every table: in `available` and in everything computed from it. The columns are those of the chart's form.
- With `2026-12-22_last_game` (in service from 22 to 28 December) and `2026-12-28_pair_net` (since 28 December), `history` and `current` have the columns of recent play and the six of
  the last game, and `history` has
  `first_game_back` and `behind_missing`. Its vacancy and pair inputs and the edges of `replacements` are computed with its own numbers.

`Chart.load` accepts such a chart: its priority, vacancy, pair and five names are leading parts of the code's, with at least the eleven
inputs of the clocks. It refuses any other difference of names. It takes the chart's own numbers, and the code's for any the chart
lacks; it refuses a number the code does not know, and another value of one in `replacement.FIXED`. `dnp_reason_out` may be true or
false.

A reader recomputes the stored chances from these files alone.

- **For a played game:** its rows of `history` and `history_pairs`, and the weights.
- **For any set of available players before a team's next game:** `current`, `replacements` and the weights. Add the team's rows of
  `history` for the season with `started` not null: these are the earlier games that `starts_like_context` compares with tonight,
  from which `first_game_back` is counted, and whose starting fives give the terms of the whole five. `behind_missing` needs the one-way edge apart_ij · fill_ij · plays_more_ij, from
  `together`, `seconds`, `fill` and `plays_more` in `replacements`.

`docs/production_model.md` gives the chart in service: every learned number to the last digit, the fixed numbers, how it was
trained, and its scores. `scripts/promote.py` writes it again when a chart is promoted, and `python scripts/describe.py` writes it at
any time.

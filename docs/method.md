# The depth chart: how it was chosen

The full specification, with every definition and weight, is `docs/depth_chart.pdf` (source: `docs/depth_chart.tex`). This note gives the
law in brief, the choices behind it, and what did not help. The theory that the pair inputs come from is `docs/theory/depth_chart_theory.pdf`.

Version `2026-12-20_depth_edge`, in service since 20 December 2026; before it `2026-12-19_replacement`. Code: `history.py` (what is known
before a game), `replacement.py` (who replaces whom, and who stands behind whom), `chart.py` (the law and its fit), `tables.py` (the outputs).

## The law

For the set A of available players, every five S ⊂ A starts with probability

    P(S | A) = exp u(S) / Σ_{B ⊂ A, |B| = 5} exp u(B)
    u(S)     = Σ_{i ∈ S} [ priority_i + vacancy_i(A) + opponent_i ] + Σ_{pairs in S} competition_ij

- **priority**: the player's own record. Decayed start rates and minutes (time constants of 25 and 5 games), share of games
  played, starts this season, whether they started the last game or the last two, whether they return from an absence or come
  from another team.
- **vacancy**: replacement history with the starters who are missing or just back, and how often the player started the season's
  earlier games with the same core players available (below).
- **opponent**: guard, big and height against the same of the opponent's projected starters.
- **competition**: two players at one position, two bigs, two guards; and, from the two players' own history, how far one stands
  behind the other, how alike and apart they are, and how much they play together (below).

The fit is exact penalised maximum likelihood over all fives (ridge 0.01).

## Who comes in for whom

The idea comes from lineup_inference (`nba_substitutions`). For an ordered pair (i goes out, j comes in), before each game:

    fill_ij = ( Σ_g w_g · places of i that j took + 3 r_d ) / ( Σ_g w_g · times i went out with j on the bench + 3 )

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

    apart_ij   = 1 − T / (s_ij + 600)
    depth edge = apart_ij · fill_ij · plays_more_ij  +  the same with i and j exchanged
    conflict   = exp(−0.7 × steps apart) · (apart_ij + apart_ji)
    lift       = log( (T + 600) / (s_ij · s_ji / (2880 · G) + 600) )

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
are not: the scripts that compared them are kept in `docs/theory/experiments/` and run against the package as it was before
(commit 7581c43).

## Confirmation on 2024-25

Fitted to 2018-19 to 2023-24 and scored on the 2,460 openings of 2024-25:

| | plain | 19 December | 20 December |
|---|---:|---:|---:|
| log loss, all | 1.479 | 1.375 | 1.284 |
| a starter missing (758) | 2.636 | 2.400 | 2.189 |
| all there, five changed (571) | 2.278 | 2.254 | 2.156 |
| all there, unchanged (1,131) | 0.301 | 0.245 | 0.236 |
| five right, all | 63.8% | 66.1% | 68.4% |
| one starter missing and the other four start (422): the place goes to the first choice | 46.0% | 54.5% | 58.5% |

The chart of 20 December less the chart of 19 December, 90% intervals from resampling games:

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

The chart of 19 December less the plain chart, 90% intervals from resampling games:

| | log loss | five right |
|---|---|---|
| all | −0.104 [−0.123, −0.086] | +2.3 points [+1.4, +3.2] |
| a starter missing | −0.236 [−0.291, −0.180] | +5.8 points [+3.4, +8.2] |
| all there, five changed | −0.024 [−0.055, +0.010] | +0.4 points [−1.4, +2.1] |
| all there, unchanged | −0.056 [−0.064, −0.049] | +0.9 points [+0.2, +1.6] |

For that chart 2024-25 was not used to choose the form, but an earlier study of the first replacement rate on that season is what
suggested the direction. Its chances were calibrated too: players given 50% to 70% started 63% of the time, those given 2% to 10% 4.6%.

## Outputs

One directory per build, `<last game date>_<hash of inputs, weights and code>`, in the hub's handoff folder.

| file | key | holds |
|---|---|---|
| `history.parquet` | game_id, team_id, person_id | what was known before every game since 2018-19, the vacancy inputs, `p_start` for the players who were available, and who started |
| `history_pairs.parquet` | game_id, team_id, person_id_a, person_id_b | the four pair inputs (`depth_edge_starters`, `depth_edge_other`, `conflict`, `lift`) of every pair of available players, before the game; `person_id_a` is the smaller id |
| `current.parquet` | team_id, person_id | the same as `history` before each team's next game: `p_start` with the last game's available players, `p_start_all_available` with the whole list |
| `replacements.parquet` | team_id, out_person_id, in_person_id | `fill`, `starts_without`, `starts_gained`, `plays_more`, `depth_edge`, `conflict`, `lift`, the sums behind them, and j's chance to start with and without i |
| `chart.json` | | the weights, and the fixed numbers of the formulas (`constants`) |

In `current` and `replacements` the opponent's terms are left out.

The files follow the chart. With a chart fitted before an input existed, a build is what that chart wrote then: with
`2026-12-19_replacement` in service there is no `history_pairs.parquet`, no `starts_like_context`, and no `depth_edge`, `conflict` or
`lift`. `Chart.load` accepts such a chart (its vacancy and pair names are the leading part of the code's) and refuses any other
difference of names or constants.

A reader recomputes the stored chances from these files alone. For a played game: its rows of `history` and `history_pairs` and the
weights. For any set of available players before a team's next game: `current`, `replacements`, the weights, and the team's rows of
`history` for the season with `started` not null, which are the earlier games that `starts_like_context` compares with tonight.

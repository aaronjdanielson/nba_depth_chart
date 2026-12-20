# The depth chart

Version `2026-12-19_replacement`. Code: `history.py` (what is known before a game), `replacement.py` (who replaces whom),
`chart.py` (the law and its fit), `tables.py` (the outputs).

## The law

For the set A of available players, every five S ⊂ A starts with probability

    P(S | A) = exp u(S) / Σ_{B ⊂ A, |B| = 5} exp u(B)
    u(S)     = Σ_{i ∈ S} [ priority_i + vacancy_i(A) + opponent_i ] + Σ_{pairs in S} competition_ij

- **priority**: the player's own record. Decayed start rates and minutes (time constants of 25 and 5 games), share of games
  played, starts this season, whether they started the last game or the last two, whether they return from an absence or come
  from another team.
- **vacancy**: replacement history with the starters who are missing or just back (below).
- **opponent**: guard, big and height against the same of the opponent's projected starters.
- **competition**: two players at one position, two bigs, two guards.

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

| input for player j | weight | reads |
|---|---:|---|
| place_open | +2.48 | a starter is missing and j did not start the last game |
| fills_missing | +0.40 | log of the mean `fill` of j for the missing |
| filled_by_missing | +0.50 | log of the mean `fill` of the missing for j |
| starts_gained_missing | +2.27 | sum of `starts_gained` over the missing |
| starts_gained_returning | −3.14 | sum of `starts_gained` over those who are back, times their recent start rate: what j may now lose |

## How the inputs were chosen

Each form was fitted to 2018-19 to 2022-23 and scored on the 2,460 openings of 2023-24.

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

## Confirmation on 2024-25

Differences from the plain chart, 90% intervals from resampling games:

| | log loss | five right |
|---|---|---|
| all | −0.104 [−0.123, −0.086] | +2.3 points [+1.4, +3.2] |
| a starter missing | −0.236 [−0.291, −0.180] | +5.8 points [+3.4, +8.2] |
| all there, five changed | −0.024 [−0.055, +0.010] | +0.4 points [−1.4, +2.1] |
| all there, unchanged | −0.056 [−0.064, −0.049] | +0.9 points [+0.2, +1.6] |

2024-25 was not used to choose the form, but an earlier study of the first replacement rate on that season is what suggested
the direction. The chances are calibrated: players given 50% to 70% started 63% of the time, those given 2% to 10% 4.6%.

## Outputs

One directory per build, `<last game date>_<hash of inputs, weights and code>`, in the hub's handoff folder.

| file | key | holds |
|---|---|---|
| `history.parquet` | game_id, team_id, person_id | what was known before every game since 2018-19, `p_start` for the players who were available, and who started |
| `current.parquet` | team_id, person_id | the same before each team's next game: `p_start` with the last game's available players, `p_start_all_available` with the whole list |
| `replacements.parquet` | team_id, out_person_id, in_person_id | `fill`, `starts_without`, `starts_gained`, `plays_more`, the sums behind them, and j's chance to start with and without i |
| `chart.json` | | the weights |

In `current` and `replacements` the opponent's terms are left out.

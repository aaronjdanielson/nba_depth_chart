# The production model

The depth chart in service: what it computes, how it was trained, and every learned parameter to the last digit. Written by `scripts/describe.py` from `artifacts/IN_SERVICE.json` and the version's `chart.json` and `provenance.json`; `scripts/promote.py` writes it again when the chart in service changes, so do not edit it by hand. Definitions are in the specification, `docs/depth_chart.pdf` (source `docs/depth_chart.tex`); how the inputs were chosen is in `docs/method.md`.

## In service

| | |
|---|---|
| version | `2026-12-20_depth_edge` |
| in service since | 2026-12-20 21:05 UTC |
| decided | the pair's own history (depth edge, conflict, lift) and the start rate in earlier games like tonight's: log loss 1.284 against 1.375 on 2024-25; the user's decision of 20 December 2026 |
| weights | `artifacts/chart/2026-12-20_depth_edge/chart.json`, sha256 `ae160b5563dbe2813d5f503492ef7eb1451004cbc1bb487c1ede3b08c7ac52e1` |
| fitted | 2026-12-20 20:40 UTC, code `317a60aae6a6` on commit `7581c43` with uncommitted changes |
| environment | Python 3.11.14; numpy 2.4.3, pandas 3.0.1, pyarrow 23.0.1, scipy 1.17.1 |

Charts in service before it:

| version | in service from | reason |
|---|---|---|
| `2026-12-19_replacement` | 2026-12-20 04:03 UTC | first version of this spoke, nothing reads it yet: recent minutes and the replacement history, log loss 1.375 against 1.479 on 2024-25 |

## What it computes

For a team's available players A and its opponent O, every five S ⊆ A starts with probability

    P(S | A, O) = exp u(S) / Σ_{B ⊆ A, |B| = 5} exp u(B)
    u(S)        = Σ_{i ∈ S} [ θ_i + v_i(A) + m_i(O) ] + Σ_{i < j in S} φ_ij

    θ_i    = Σ_k w_priority[k] · x_ik                          11 inputs
    v_i(A) = Σ_k w_vacancy[k] · z_ik(A)                        6 inputs
    m_i(O) = Σ_k w_opponent[k] · b_ik · (δ_O[k] − δ̄[k])          3 inputs
    φ_ij   = Σ_k w_pair[k] · c_ijk                             7 inputs

Every five is counted, so none is approximated away, and a five with an unavailable player has probability zero. A player's chance to start is the sum of the probabilities of the fives that hold them; the chances of the available players add up to five. Only differences between players count: there is no intercept. b_i is (guard, big, height) of player i and δ_O the same of the opponent's available players, weighted by their long start rates. With no opponent known (the forecasts before a team's next game) m_i is left out.

## How it was trained

1. **Openings.** Every regular-season team-game of 2018-19 to 2023-24 whose rotation is known in every second and that had five starters: 14,117. For each, the inputs of every available player as they stood before the game, and the five that started. The inputs come from one walk through the games in date order; all rows of a date are written before any result of that date is read.
2. **Objective.** All 27 weights at once, by penalised maximum likelihood: minimise Σ_g −log P(S_g | A_g, O_g) + (λ/2)‖w‖², λ = 0.01. The likelihood is exact (every five of every available set) and convex, so the optimum is unique.
3. **Solver.** `scipy.optimize.minimize`, L-BFGS-B, from w = 0 with the exact gradient; maxiter 500, ftol 1e-13, gtol 1e-08 (the settings in `chart.py`); the objective is divided by the number of openings. It converged: the penalised loss per opening at the optimum is 1.2457313.
4. **Not iterated.** δ̄ (`opponent_mean`) is the mean over the fitted openings of a team's own projected build: guards, bigs and height of its available players, weighted by their long start rates. It centres the opponent term and is not penalised.
5. **Scored** once on the openings of 2024-25 (below). Later seasons are forecast and not scored.
6. **Reproduce.** The fit is deterministic: on 20 December 2026, refitting the forms of the stored charts of 19 and 20 December returned their weights exactly. With this repository's code:

```python
from nba_depth_chart import chart as C
from nba_depth_chart.build import Inputs
rows, _ = Inputs.read("2025-07-01").walk(); ops = C.openings(rows)
chart = C.fit([o for o in ops if o.season <= 2024], priority=C.PRIORITY[:11], vacancy=C.VACANCY[:6])
```

`scripts/fit.py <new version>` does the same for the full form of the code (14 priority, 8 vacancy and 7 pair inputs), scores it and stores it as a new version; `scripts/promote.py` puts a version in service, only when the user decides.

## Learned parameters

27 weights and the 3 numbers of δ̄: 30 numbers learned from the data. A weight multiplies its input in the law above. The inputs overlap, so a weight is the effect of its input with the others held fixed. 'Exact' is the value stored in `chart.json`, to the last digit.

### Priority θ_i: the player's own record, the same whoever else is available (11)

| | name in chart.json | input | weight | exact |
|---:|---|---|---:|---|
| 1 | `start_long_logit` | log-odds of the long start rate (time constant 25 games), the rate kept within 0.01 and 0.99 | +0.301 | `+0.3009590545619164` |
| 2 | `start_short` | short start rate (time constant 5 games) | +0.330 | `+0.33000954139209354` |
| 3 | `minutes_long_48` | long average of minutes a game, divided by 48 | -2.465 | `-2.464949417358574` |
| 4 | `played_long` | long share of available games in which the player played | +0.108 | `+0.1080491447231913` |
| 5 | `returning` | 1 if the player missed at least one of this team's games since their last available one | +0.360 | `+0.3601338248823774` |
| 6 | `new_team` | 1 if their last available game was for another team | +0.839 | `+0.8385471689581965` |
| 7 | `prev_started` | 1 if they started the team's last game with a complete rotation | +1.026 | `+1.0256063711736891` |
| 8 | `local_rate` | ℓ: the share of this season's available games with the team that they started | +1.674 | `+1.6738507425600455` |
| 9 | `local_rate_x_games` | ℓ · min(n, 10) / 10, where n is the number of games ℓ rests on | -1.257 | `-1.2566818595101443` |
| 10 | `started_last2` | 1 if they started both of the team's last two games this season | +0.461 | `+0.4614790678712164` |
| 11 | `minutes_short_48` | short average of minutes a game, divided by 48 | +8.942 | `+8.941770249778724` |

### Vacancy v_i(A): who steps in for tonight's missing starters (6)

| | name in chart.json | input | weight | exact |
|---:|---|---|---:|---|
| 1 | `place_open` | o_j | +1.472 | `+1.4717229455957077` |
| 2 | `fills_missing` | o_j · log of the mean over D of fill(i → j): how often j has taken their place | +0.316 | `+0.31627133834910165` |
| 3 | `filled_by_missing` | o_j · log of the mean over D of fill(j → i): how often they have taken j's place | +0.289 | `+0.2892029785675089` |
| 4 | `starts_gained_missing` | sum over D of gain(i → j): how much more often j started the games they missed | +1.113 | `+1.1133972550380014` |
| 5 | `starts_gained_returning` | sum over the players back from an absence of their short start rate × gain(i → j): what j may give back | -1.687 | `-1.686757132379675` |
| 6 | `starts_like_context` | n / (n + 1) · (k / n − ℓ_j): how much more often j started the season's earlier games with the same core players available | +2.091 | `+2.0913742005762375` |

### Opponent m_i(O): position and height against the opponent's projected starters (3)

| | name in chart.json | input | weight | exact |
|---:|---|---|---:|---|
| 1 | `guard_x_guards` | 1 for a guard (either guard step) × the opponent's projected guards less δ̄₁ | +0.005 | `+0.004651601941278025` |
| 2 | `big_x_bigs` | 1 for a big (either big step) × the opponent's projected bigs less δ̄₂ | +0.639 | `+0.6386788566537153` |
| 3 | `height_x_height` | the player's scaled height × the opponent's projected height less δ̄₃ | +0.099 | `+0.09862711904993417` |

δ̄ (`opponent_mean`):

| | of | value | exact |
|---:|---|---:|---|
| 1 | guards | 0.4999 | `+0.4998697599410788` |
| 2 | bigs | 0.2154 | `+0.21542591938243585` |
| 3 | height | 0.1481 | `+0.148118056770277` |

### Competition φ_ij: two players of one five, summed over the ten pairs (7)

| | name in chart.json | input | weight | exact |
|---:|---|---|---:|---|
| 1 | `same_position` | 1 for two players at one listed position | +0.194 | `+0.19371748175650227` |
| 2 | `two_bigs` | 1 for two bigs | -0.234 | `-0.233719324462568` |
| 3 | `two_guards` | 1 for two guards | -0.102 | `-0.1023502167028621` |
| 4 | `depth_edge_starters` | the depth edge of two players who both started the team's last game | -0.488 | `-0.48767018394595546` |
| 5 | `depth_edge_other` | the depth edge of any other pair | -3.114 | `-3.1144626132058106` |
| 6 | `conflict` | closeness of their positions × (apart_ij + apart_ji): alike, and seldom on court together | -0.446 | `-0.4461635928343012` |
| 7 | `lift` | log of (seconds together + 600) / (seconds together expected from their minutes + 600) | +0.266 | `+0.2658439785078168` |

## Fixed numbers (set, not learned)

Saved with the weights under `constants`; the code refuses the chart if one of them differs from its own.

| name | value | meaning |
|---|---|---|
| `league_fill` | `[0.2234, 0.1592, 0.0864, 0.0367, 0.0238]` | r_d: the league's fill rate for two players 0 to 4 position steps apart (every substitution of 2018-19 to 2023-24) |
| `prior_openings` | `3.0` | openings of prior weight that pull a fill rate toward r_d |
| `prior_games` | `3.0` | games of prior weight in the starts gained |
| `positions` | `["PG", "SG", "SF", "PF", "C"]` | the five listed positions, in order |
| `near_step` | `0.7` | the closeness of two positions falls by exp(−0.7) a step |
| `apart_seconds` | `600.0` | seconds added to the time a pair could have shared (apart, lift) |
| `game_seconds` | `2880` | seconds of regulation (lift) |
| `core` | `8` | players in a team's core (starts in like games) |
| `context_fade` | `0.98` | fade per earlier game (starts in like games) |
| `context_prior` | `1.0` | games of prior weight (starts in like games) |
| `context_floor` | `0.0001` | weight below which an earlier game is left out (starts in like games) |

In the code, not saved with the weights (the values of the code that wrote this document):

- The player's clock: time constants of 25 and 5 games; averages pulled toward the league's running mean with the weight of 3 games, and toward 18 minutes, 0.8 played and 0.38 started before the league has any history (`history.py`).
- The replacement history fades by 0.97 a team game (substitutions, time together, who plays longer, starts without) and by 0.90 (places taken and the starts behind the gains), and is multiplied by 0.5 at a new season (`history.py`).
- Height is scaled as (inches − 78.2) / 3.3; a player with no listing is a small forward (SF) (`games.py`).
- Ridge λ = 0.01; a list longer than 22 is cut to its 22 best players before the fives are counted, which happens only when the whole list is treated as available (`chart.py`).

## Scores

Log loss: the mean of −log P of the five that started. Five right: the most likely five is the one that started. Starters right: starters of the most likely five who started.

| openings | number | log loss | five right | starters right |
|---|---:|---:|---:|---:|
| 2024-25 to 31 January: all | 1,422 | 1.2025 | 71.0% | 4.672 |
| 2024-25 to 31 January: a starter of the last game missing | 378 | 2.2289 | 41.5% | 4.323 |
| 2024-25 to 31 January: all five there, five changed | 318 | 2.2263 | 45.6% | 4.399 |
| 2024-25 to 31 January: all five there, unchanged | 726 | 0.2197 | 97.4% | 4.974 |
| 2024-25 from 1 February: all | 1,038 | 1.3948 | 64.8% | 4.601 |
| 2024-25 from 1 February: a starter of the last game missing | 380 | 2.1500 | 45.3% | 4.350 |
| 2024-25 from 1 February: all five there, five changed | 253 | 2.0672 | 43.9% | 4.399 |
| 2024-25 from 1 February: all five there, unchanged | 405 | 0.2661 | 96.3% | 4.963 |
| 2024-25 season: all | 2,460 | 1.2836 | 68.4% | 4.642 |
| 2024-25 season: a starter of the last game missing | 758 | 2.1894 | 43.4% | 4.336 |
| 2024-25 season: all five there, five changed | 571 | 2.1558 | 44.8% | 4.399 |
| 2024-25 season: all five there, unchanged | 1,131 | 0.2363 | 97.0% | 4.970 |

## Inputs read

The hub's tables and files as `scripts/fit.py` read them, to fit and to score.

| table or file | rows |
|---|---:|
| `nba.games` | 8,289 |
| `nba.box_players` | 213,968 |
| `nba.game_inactives` | 66,956 |
| `nba.players` | 7,555 |
| `nba.player_directory` | 7,967 |
| `standard/player_stints/NBA/2019.parquet` | |
| `standard/player_stints/NBA/2020.parquet` | |
| `standard/player_stints/NBA/2021.parquet` | |
| `standard/player_stints/NBA/2022.parquet` | |
| `standard/player_stints/NBA/2023.parquet` | |
| `standard/player_stints/NBA/2024.parquet` | |
| `standard/player_stints/NBA/2025.parquet` | |

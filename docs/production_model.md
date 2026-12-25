# The production model

The depth chart in service: what it computes, how it was trained, and every learned parameter to the last digit. Written by `scripts/describe.py` from `artifacts/IN_SERVICE.json` and the version's `chart.json` and `provenance.json`; `scripts/promote.py` writes it again when the chart in service changes, so do not edit it by hand. Definitions are in the specification, `docs/depth_chart.pdf` (source `docs/depth_chart.tex`); how the inputs were chosen is in `docs/method.md`.

## In service

| | |
|---|---|
| version | `2026-12-22_last_game` |
| in service since | 2026-12-22 22:31 UTC |
| decided | the team's last game (who started its second half, the minutes, the margin, starts in a row), shapes of the clock's inputs, terms of the whole five and numbers of its own, with who could play corrected (dnp_reason_out): on 2024-25 log loss 1.102 against 1.229 for 2026-12-20_depth_edge counted the same way and 1.183 for the corrected chart of recent play (-0.082, 90% interval -0.097 to -0.067); most likely five right 70.8%; the user's decision of 22 December 2026 |
| weights | `artifacts/chart/2026-12-22_last_game/chart.json`, sha256 `8f5e9d878578e76b02cb7032823511b06d2d6d13f99922a5c53145a797f13012` |
| fitted | 2026-12-22 19:41 UTC, code `62bd349e6b4a` on commit `539151c` with uncommitted changes |
| environment | Python 3.11.14; numpy 2.4.3, pandas 3.0.1, pyarrow 23.0.1, scipy 1.17.1 |

Charts in service before it:

| version | in service from | reason |
|---|---|---|
| `2026-12-19_replacement` | 2026-12-20 04:03 UTC | first version of this spoke, nothing reads it yet: recent minutes and the replacement history, log loss 1.375 against 1.479 on 2024-25 |
| `2026-12-20_depth_edge` | 2026-12-20 21:05 UTC | the pair's own history (depth edge, conflict, lift) and the start rate in earlier games like tonight's: log loss 1.284 against 1.375 on 2024-25; the user's decision of 20 December 2026 |

## What it computes

For a team's available players $A$ and its opponent $O$, every five $S \subseteq A$ starts with probability

```math
\begin{aligned}
P(S \mid A, O) &= \frac{\exp u(S)}{\sum_{B \subseteq A,\ |B| = 5} \exp u(B)} \\
u(S) &= \sum_{i \in S} \bigl[\theta_i + v_i(A) + m_i(O)\bigr] + \sum_{i < j \in S} \phi_{ij} + \psi(S)
\end{aligned}
```

```math
\begin{aligned}
\theta_i &= \textstyle\sum_k w^{\text{priority}}_k\, x_{ik} && \text{28 inputs} \\
v_i(A) &= \textstyle\sum_k w^{\text{vacancy}}_k\, z_{ik}(A) && \text{8 inputs} \\
m_i(O) &= \textstyle\sum_k w^{\text{opponent}}_k\, b_{ik}\, (\delta_{O,k} - \bar\delta_k) && \text{3 inputs} \\
\phi_{ij} &= \textstyle\sum_k w^{\text{pair}}_k\, c_{ijk} && \text{7 inputs} \\
\psi(S) &= \textstyle\sum_k w^{\text{five}}_k\, f_k(S) && \text{13 inputs}
\end{aligned}
```

Every five is counted, so none is approximated away, and a five with an unavailable player has probability zero. A player's chance to start is the sum of the probabilities of the fives that hold them; the chances of the available players add up to five. Only differences between players count: there is no intercept. $b_i$ is (guard, big, height) of player $i$ and $\delta_O$ the same of the opponent's available players, weighted by their long start rates. With no opponent known (the forecasts before a team's next game) $m_i$ is left out. $\psi(S)$ scores the five as a whole: its make-up of guards and bigs, how far its height is from that of the team's last five, and how often it started the season's earlier games.

Only the weights and δ̄ are learned from data, once, and every team, player and pair shares them. The inputs are counted, not learned: each player's record and the edges of the team's replacement graph (who has come in for whom during games and who started more often when another was out, who stands behind whom, conflict and lift) are computed again before every game from the earlier games, with the fixed numbers below. No player or pair has a parameter of its own.

## How it was trained

1. **Openings.** Every regular-season team-game of 2018-19 to 2023-24 whose rotation is known in every second and that had five starters: 14,117. For each, the inputs of every available player as they stood before the game, and the five that started. The inputs come from one walk through the games in date order; all rows of a date are written before any result of that date is read. A player was not available if the official inactive list named them or the box score marked them DND, NWT or INACTIVE, or DNP for a reason other than the coach's decision (injury or illness, rest, suspension, personal reasons, a trade). Anyone who played was available (`games.rosters`, `dnp_reason_out` true).
2. **Objective.** All 59 weights at once, by penalised maximum likelihood: minimise Σ_g −log P(S_g | A_g, O_g) + (λ/2)‖w‖², λ = 0.01. The likelihood is exact (every five of every available set) and convex, so the optimum is unique.
3. **Solver.** `scipy.optimize.minimize`, L-BFGS-B, from w = 0 with the exact gradient; maxiter 20000, ftol 1e-13, gtol 1e-08 (the settings in `chart.py`, with the most steps of the form in `scripts/fit.py`); the objective is divided by the number of openings. It converged in 681 steps: the penalised loss per opening at the optimum is 0.9792810.
4. **Not iterated.** δ̄ (`opponent_mean`) is the mean over the fitted openings of a team's own projected build: guards, bigs and height of its available players, weighted by their long start rates. It centres the opponent term and is not penalised.
5. **Scored** once on the openings of 2024-25 (below). Later seasons are forecast and not scored.
6. **Reproduce.** The fit is deterministic: on 20 December 2026, refitting the forms of the stored charts of 19 and 20 December returned their weights exactly. With this repository's code:

```python
from nba_depth_chart import chart as C
from nba_depth_chart.build import Inputs
k = C.Chart.load("artifacts/chart/2026-12-22_last_game/chart.json").constants          # the chart's own numbers
rows, _ = Inputs.read("2025-07-01").walk(dnp_reason_out=True, constants=k); ops = C.openings(rows, k)
chart = C.fit([o for o in ops if o.season <= 2024], constants=k, maxiter=20000)
```

`scripts/fit.py <new version>` does the same for the full form of the code (28 priority, 8 vacancy, 7 pair and 13 five inputs, with the numbers chosen on 22 December 2026), and `--form recent_play`, `--form depth_edge` or `--plain` for the earlier forms; it scores the chart and stores it as a new version. `scripts/promote.py` puts a version in service, only when the user decides.

## Learned parameters

59 weights and the 3 numbers of δ̄: 62 numbers learned from the data. A weight multiplies its input in the law above. The inputs overlap, so a weight is the effect of its input with the others held fixed. 'Exact' is the value stored in `chart.json`, to the last digit.

### Priority θ_i: the player's own record, the same whoever else is available (28)

| | name in chart.json | input | weight | exact |
|---:|---|---|---:|---|
| 1 | `start_long_logit` | log-odds of the long start rate (time constant 25 games), the rate kept within 0.01 and 0.99 | +0.290 | `+0.2902565183685002` |
| 2 | `start_short` | short start rate (time constant 5 games) | +0.730 | `+0.7300021637374522` |
| 3 | `minutes_long_48` | long average of minutes a game, divided by 48 | +0.835 | `+0.8348478706864075` |
| 4 | `played_long` | long share of available games in which the player played | +0.635 | `+0.634613772983584` |
| 5 | `returning` | 1 if the player missed at least one of this team's games since their last available one | -1.840 | `-1.8395814805601338` |
| 6 | `new_team` | 1 if their last available game was for another team | -0.997 | `-0.9966302327671392` |
| 7 | `prev_started` | 1 if they started the team's last game with a complete rotation | +0.435 | `+0.43522313781565425` |
| 8 | `local_rate` | ℓ: the share of this season's available games with the team that they started | +1.517 | `+1.5174975005270905` |
| 9 | `local_rate_x_games` | ℓ · min(n, 10) / 10, where n is the number of games ℓ rests on | -1.082 | `-1.0824394675278837` |
| 10 | `started_last2` | 1 if they started both of the team's last two games this season | +0.206 | `+0.2058650193619187` |
| 11 | `minutes_short_48` | short average of minutes a game, divided by 48 | +2.354 | `+2.3543452821622965` |
| 12 | `game_score_short_10` | game score per 36 minutes, time constant 5 games, pulled toward the league's rate by 60 minutes; divided by 10 | +0.421 | `+0.42054576589075293` |
| 13 | `plus_minus_long_10` | plus-minus per 48 minutes, time constant 25 games, pulled toward zero by 300 minutes; divided by 10 | +0.415 | `+0.41542804851208853` |
| 14 | `plus_minus_short_10` | the same with time constant 5 games; divided by 10 | +0.069 | `+0.06879709715949814` |
| 15 | `promoted_half` | 1 if they did not start the team's last complete game and were on court when its second half began | +0.926 | `+0.9257152908083616` |
| 16 | `pulled_half` | 1 if they started it and were not on court when its second half began | -1.088 | `-1.0882434984755793` |
| 17 | `minutes_starter_10` | for a starter of the last complete game: their minutes in it less the long average, divided by 10 | +0.328 | `+0.32752376419242574` |
| 18 | `minutes_reserve_10` | the same for a player who was available for it and did not start it | +0.203 | `+0.20271103709919436` |
| 19 | `margin_starter_10` | for a starter of the last complete game: the team's margin in its last game, within ±30, divided by 10 | +0.282 | `+0.2816069298717759` |
| 20 | `start_run_log` | for a starter of the last complete game: log(1 + the starts in a row, this season, up to it) | +0.446 | `+0.44552402742444797` |
| 21 | `returning_x_start_long_logit` | returning × the log-odds of the long start rate | +0.018 | `+0.017902849475448745` |
| 22 | `returning_x_minutes_short_48` | returning × the short average of minutes / 48 | +4.504 | `+4.504242501456488` |
| 23 | `new_team_x_minutes_long_48` | new_team × the long average of minutes / 48 | +4.466 | `+4.466275186803671` |
| 24 | `start_long_logit_above_-2` | the log-odds of the long start rate above −2 (zero below) | -0.200 | `-0.19956051832586108` |
| 25 | `start_long_logit_above_0` | the log-odds of the long start rate above 0 | -0.031 | `-0.0310449347891869` |
| 26 | `start_long_logit_above_2` | the log-odds of the long start rate above 2 | +0.727 | `+0.7265843966726269` |
| 27 | `minutes_long_48_above_0.25` | the long average of minutes / 48 above 0.25 (12 minutes) | -1.156 | `-1.1564088745290488` |
| 28 | `minutes_long_48_above_0.5` | the long average of minutes / 48 above 0.5 (24 minutes) | +2.292 | `+2.291867639362189` |

### Vacancy v_i(A): who steps in for tonight's missing starters (8)

| | name in chart.json | input | weight | exact |
|---:|---|---|---:|---|
| 1 | `place_open` | o_j | +0.826 | `+0.826443431702195` |
| 2 | `fills_missing` | o_j · log of the mean over D of fill(i → j): how often j has taken their place | +0.146 | `+0.14561952218664298` |
| 3 | `filled_by_missing` | o_j · log of the mean over D of fill(j → i): how often they have taken j's place | +0.268 | `+0.26794569399062035` |
| 4 | `starts_gained_missing` | sum over D of gain(i → j): how much more often j started the games they missed | +0.680 | `+0.6796191239312186` |
| 5 | `starts_gained_returning` | sum over the players back from an absence of their short start rate × gain(i → j): what j may give back | -0.740 | `-0.74020758079398` |
| 6 | `starts_like_context` | n / (n + 1) · (k / n − ℓ_j): how much more often j started the season's earlier games with the same core players available | +1.313 | `+1.313141659095727` |
| 7 | `first_game_back` | a starter's first game back: starts / (games + 1) over their last ten available games before the absence | +0.846 | `+0.8457617649697599` |
| 8 | `behind_missing` | sum over D of apart · fill · plays_more (i → j): how far j stands directly behind the missing | +1.838 | `+1.8384349587376085` |

### Opponent m_i(O): position and height against the opponent's projected starters (3)

| | name in chart.json | input | weight | exact |
|---:|---|---|---:|---|
| 1 | `guard_x_guards` | 1 for a guard (either guard step) × the opponent's projected guards less δ̄₁ | +0.062 | `+0.061932563630613315` |
| 2 | `big_x_bigs` | 1 for a big (either big step) × the opponent's projected bigs less δ̄₂ | +0.785 | `+0.7854023837782788` |
| 3 | `height_x_height` | the player's scaled height × the opponent's projected height less δ̄₃ | +0.122 | `+0.12202505292462798` |

δ̄ (`opponent_mean`):

| | of | value | exact |
|---:|---|---:|---|
| 1 | guards | 0.4993 | `+0.49933169095641267` |
| 2 | bigs | 0.2170 | `+0.21702072693111774` |
| 3 | height | 0.1535 | `+0.15350047876543646` |

### Competition φ_ij: two players of one five, summed over the ten pairs (7)

| | name in chart.json | input | weight | exact |
|---:|---|---|---:|---|
| 1 | `same_position` | 1 for two players at one listed position | -0.077 | `-0.07653897602433309` |
| 2 | `two_bigs` | 1 for two bigs | -0.644 | `-0.6443227276565461` |
| 3 | `two_guards` | 1 for two guards | -0.187 | `-0.18714225086888703` |
| 4 | `depth_edge_starters` | the depth edge of two players who both started the team's last game | +0.444 | `+0.4442723436116702` |
| 5 | `depth_edge_other` | the depth edge of any other pair | -2.216 | `-2.2155037228017425` |
| 6 | `conflict` | closeness of their positions × (apart_ij + apart_ji): alike, and seldom on court together | -0.357 | `-0.35696668754422733` |
| 7 | `lift` | log of (seconds together + 150) / (seconds together expected from their minutes + 150) | +0.215 | `+0.2145526262502552` |

### Five ψ(S): the five as a whole (13)

| | name in chart.json | input | weight | exact |
|---:|---|---|---:|---|
| 1 | `height_change` | −(the five's summed scaled height less that of the team's last five)²; zero unless all of the last five are listed | +0.089 | `+0.0893248320171262` |
| 2 | `times_started` | log(1 + the times this five started the season's earlier complete games) | +0.149 | `+0.1490048551742552` |
| 3 | `makeup_g3_b1` | 1 for a five of 3 guards and 1 big (either guard step, either big step), against two guards and a big | +0.171 | `+0.17065748627661873` |
| 4 | `makeup_g2_b2` | 1 for a five of 2 guards and 2 bigs (either guard step, either big step), against two guards and a big | +0.175 | `+0.17548371988370853` |
| 5 | `makeup_g3_b2` | 1 for a five of 3 guards and 2 bigs (either guard step, either big step), against two guards and a big | +0.853 | `+0.8533344655444594` |
| 6 | `makeup_g4_b1` | 1 for a five of 4 guards and 1 big (either guard step, either big step), against two guards and a big | +0.504 | `+0.5038772265808185` |
| 7 | `makeup_g2_b0` | 1 for a five of 2 guards and 0 bigs (either guard step, either big step), against two guards and a big | +0.071 | `+0.07129492452307565` |
| 8 | `makeup_g3_b0` | 1 for a five of 3 guards and 0 bigs (either guard step, either big step), against two guards and a big | -0.214 | `-0.21385624806829648` |
| 9 | `makeup_g1_b1` | 1 for a five of 1 guard and 1 big (either guard step, either big step), against two guards and a big | -0.114 | `-0.11411908553736934` |
| 10 | `makeup_g1_b2` | 1 for a five of 1 guard and 2 bigs (either guard step, either big step), against two guards and a big | -0.166 | `-0.16614877561055683` |
| 11 | `makeup_g4_b0` | 1 for a five of 4 guards and 0 bigs (either guard step, either big step), against two guards and a big | +0.065 | `+0.065160446445946` |
| 12 | `makeup_g2_b3` | 1 for a five of 2 guards and 3 bigs (either guard step, either big step), against two guards and a big | +1.452 | `+1.4515398676532725` |
| 13 | `makeup_other` | 1 for any other make-up | +0.053 | `+0.05321303330086419` |

## Fixed numbers (set, not learned)

Saved with the weights under `constants`. The code computes the chart's inputs with these numbers, and with its own (`replacement.CONSTANTS`) for any the chart lacks. It refuses a chart with a number it does not know, or with another value of one that describes the data rather than the model (`positions`, `game_seconds`, `game_score`, `height_in`, `half_second`, `margin_clip`). `dnp_reason_out` says who was available.

| name | value | meaning |
|---|---|---|
| `league_fill` | `[0.2234, 0.1592, 0.0864, 0.0367, 0.0238]` | r_d: the league's fill rate for two players 0 to 4 position steps apart (every substitution of 2018-19 to 2023-24) |
| `prior_openings` | `3.0` | openings of prior weight that pull a fill rate toward r_d |
| `prior_games` | `0.5` | games of prior weight in the starts gained |
| `positions` | `["PG", "SG", "SF", "PF", "C"]` | the five listed positions, in order |
| `near_step` | `0.2` | the closeness of two positions falls by exp(−0.2) a step |
| `apart_seconds` | `150.0` | seconds added to the time a pair could have shared (apart, lift) |
| `game_seconds` | `2880` | seconds of regulation (lift) |
| `core` | `8` | players in a team's core (starts in like games) |
| `context_fade` | `0.95` | fade per earlier game (starts in like games) |
| `context_prior` | `1.0` | games of prior weight (starts in like games) |
| `context_floor` | `0.0001` | weight below which an earlier game is left out (starts in like games) |
| `back_games` | `3` | games before an absence over which a returning starter's start rate is taken |
| `back_prior` | `1.0` | games of prior weight toward zero in that rate |
| `game_score` | `{"PTS": 1.0, "FGM": 0.4, "FGA": -0.7, "FTM": 0.4, "FTA": -0.4, "OREB": 0.7, "DREB": 0.3, "AST": 0.7, "STL": 1.0, "BLK": 0.7, "PF": -0.4, "TOV": -1.0}` | weights of the box score's numbers in the game score |
| `game_score_rate` | `0.3708` | the league's game score a minute, 2018-19 to 2023-24 |
| `game_score_minutes` | `60.0` | minutes of prior weight toward that rate |
| `plus_minus_minutes` | `300.0` | minutes of prior weight toward zero in plus-minus |
| `play_games` | `[2.0, 25.0]` | time constants of recent play, in games |
| `clock_games` | `[2.0, 25.0]` | time constants of the player's clock (start, minutes and played rates), in games |
| `clock_prior_games` | `1.0` | games of prior weight that pull the player's clock toward the league's running mean |
| `pair_fade` | `[0.93, 0.9]` | fades a team game of the slow and the fast counts of the replacement history |
| `pair_season` | `0.5` | factor on the replacement history at a new season |
| `height_in` | `[78.2, 3.3]` | centre and scale of the height feature, in inches |
| `half_second` | `1441` | the second at which a game's second-half five is read |
| `margin_clip` | `30.0` | the last margin counts up to this many points either way |
| `dnp_reason_out` | `true` | true: a player the box score marks DNP for a reason other than the coach's decision was not available (`games.rosters`) |

In the code, not saved with the weights (the values of the code that wrote this document):

- The player's clock, before the league has any history: 18 minutes, 0.8 played and 0.38 started (`history.py`).
- A player with no listing is a small forward (SF) (`games.py`).
- Ridge λ = 0.01; a list longer than 22 is cut to its 22 best players before the fives are counted, which happens only when the whole list is treated as available (`chart.py`).

## Scores

Log loss: the mean of −log P of the five that started. Five right: the most likely five is the one that started. Starters right: starters of the most likely five who started.

| openings | number | log loss | five right | starters right |
|---|---:|---:|---:|---:|
| 2024-25 to 31 January: all | 1,422 | 1.0124 | 73.1% | 4.707 |
| 2024-25 to 31 January: a starter of the last game missing | 393 | 1.9583 | 45.8% | 4.397 |
| 2024-25 to 31 January: all five there, five changed | 303 | 1.8380 | 50.5% | 4.469 |
| 2024-25 to 31 January: all five there, unchanged | 726 | 0.1558 | 97.4% | 4.974 |
| 2024-25 from 1 February: all | 1,038 | 1.2237 | 67.6% | 4.634 |
| 2024-25 from 1 February: a starter of the last game missing | 384 | 1.9554 | 45.8% | 4.367 |
| 2024-25 from 1 February: all five there, five changed | 249 | 1.8202 | 51.4% | 4.482 |
| 2024-25 from 1 February: all five there, unchanged | 405 | 0.1633 | 98.3% | 4.980 |
| 2024-25 season: all | 2,460 | 1.1016 | 70.8% | 4.676 |
| 2024-25 season: a starter of the last game missing | 777 | 1.9569 | 45.8% | 4.382 |
| 2024-25 season: all five there, five changed | 552 | 1.8300 | 50.9% | 4.475 |
| 2024-25 season: all five there, unchanged | 1,131 | 0.1585 | 97.7% | 4.976 |

## Who comes in: the entry law

| | |
|---|---|
| version | `2026-12-23_entry` |
| in service since | 2026-12-23 18:23 UTC |
| decided | who comes in when starters leave the court during a game: on 2024-25 log loss 0.945 against 1.237 for the fill rates alone (-0.292, 90% interval -0.303 to -0.280), the set that came in the most likely one 66.7% of the time against 61.3%; builds add entries, history_replacements and history_own, which the rotation model's in-game step reads; the user's decision of 23 December 2026 |
| weights | `artifacts/entry/2026-12-23_entry/entry.json`, sha256 `1b3763e1c96e01ca18c31c9021f00097ab0fc1b12a642ce6a6f8952a7701b24c` |
| fitted | 2026-12-23 15:14 UTC, code `2730ab6b4ecd` on commit `4193759` with uncommitted changes, with the walk of the chart `2026-12-22_last_game` |

When the starters Out leave the five on court $C$ for the first time in a game, as many come in from the bench $B$, the available players who did not start and are not on court. Every set $I$ of $|\text{Out}|$ players of $B$ comes in with probability

```math
\begin{aligned}
P(\text{In} = I \mid \text{Out}, C, A) &= \frac{\exp \sum_{j \in I} s_j}{\sum_{I' \subseteq B,\ |I'| = |\text{Out}|} \exp \sum_{j \in I'} s_j} \\
s_j &= \sum_{i \in \text{Out}} w^\top x^{\text{leave}}_{ij} + \sum_{c \in C \setminus \text{Out}} w^\top x^{\text{stay}}_{jc} + w^\top x^{\text{own}}_j
\end{aligned}
```

Its inputs are counted before the game by the walk of the chart above, with its numbers. The 13 weights are learned once, by penalised maximum likelihood over every set that could have come in (ridge λ = 0.001), with `scipy.optimize.minimize`, L-BFGS-B, from zero with the exact gradient, from the 37,234 times a starter left the court for the first time in a regulation game of 2018-19 to 2023-24; it converged in 45 steps. Left out (counted over every season read): 11,901 a starter or an unavailable player came in; 5,071 a period begins. `scripts/fit_entry.py` fits and stores a version; the nightly tables give, for each team's next game, every input, the three parts of s_j and the chance each player comes in when a starter of the most likely five leaves (`entries`); and, for every played game, the three parts as they stood before it (`history_replacements`, `history_own`).

Log loss: the mean of −log P of the set that came in. The counted graph: the fill rates alone, shared out over the bench. The interval is for the difference, from 2,000 resamples of team-games.

| scored on | events | log loss | set right | counted graph | its set right | difference | 90% interval |
|---|---:|---:|---:|---:|---:|---:|---|
| 2023-24, fitted to 2018-19 to 2022-23 | 6,062 | 0.9066 | 69.9% | 1.1885 | 65.8% | -0.2819 | -0.2934 to -0.2701 |
| 2024-25, fitted to 2018-19 to 2023-24 | 6,032 | 0.9452 | 66.7% | 1.2367 | 61.3% | -0.2915 | -0.3031 to -0.2795 |

### Learned parameters (13)

| | name in entry.json | term | input | weight | exact |
|---:|---|---|---|---:|---|
| 1 | `fill` | subs-in-for rate | Σ over the starters who leave, i: log of the rate at which j has taken i's place when i went out with j on the bench | +0.644 | `+0.6444100850575516` |
| 2 | `near` | position match | Σ over i: closeness of their listed positions, exp(−0.2 × the steps between them) | +0.428 | `+0.42813636491044377` |
| 3 | `apart` | time apart | Σ over i: the share of j's time spent without i, 1 − (seconds together) / (j's seconds + 150) | -0.127 | `-0.12728308001771876` |
| 4 | `plays_less` | plays behind | Σ over i: log of the rate at which i has played longer than j | +0.163 | `+0.16303820092813742` |
| 5 | `edge` | backup | Σ over i: the depth edge from i to j, apart × fill × plays_more | +3.576 | `+3.5760448376039395` |
| 6 | `lift` | shares the floor | Σ over the players who stay on court, c: j and c on court together more than their minutes alone would give | +0.309 | `+0.3087537691625039` |
| 7 | `conflict` | same spot | Σ over c: closeness of position × how seldom j and c are on court together | -0.660 | `-0.6601364364241467` |
| 8 | `bigs` | two bigs | 1 for a big j × the bigs who stay on court | -0.362 | `-0.36227336084753997` |
| 9 | `guards` | two guards | 1 for a guard j × the guards who stay on court | +0.010 | `+0.009626835845645386` |
| 10 | `minutes_long_48` | minutes | long average of minutes a game, divided by 48 (own) | +0.453 | `+0.45276923875483976` |
| 11 | `start_long_logit` | starter rate | log-odds of the long start rate (time constant 25 games), the rate kept within 0.01 and 0.99 (own) | +0.019 | `+0.019023964962159863` |
| 12 | `played_long` | plays when available | long share of available games in which the player played (own) | -0.310 | `-0.31025707696278615` |
| 13 | `minutes_short_48` | recent minutes | short average of minutes a game, divided by 48 (own) | +3.732 | `+3.7322161654712755` |

## Glossary

Basketball terms for the inputs, and the code names the weights are stored under. For a pair, j is the player who might come in (or start), i one who goes out (or is missing), c a teammate who stays on the floor.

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

## Inputs read

The hub's tables and files as `scripts/fit.py` read them, to fit and to score.

| table or file | rows |
|---|---:|
| `nba.games` | 8,289 |
| `nba.box_players` | 213,968 |
| `nba.game_inactives` | 66,956 |
| `nba.players` | 7,556 |
| `nba.player_directory` | 7,967 |
| `standard/player_stints/NBA/2019.parquet` | |
| `standard/player_stints/NBA/2020.parquet` | |
| `standard/player_stints/NBA/2021.parquet` | |
| `standard/player_stints/NBA/2022.parquet` | |
| `standard/player_stints/NBA/2023.parquet` | |
| `standard/player_stints/NBA/2024.parquet` | |
| `standard/player_stints/NBA/2025.parquet` | |

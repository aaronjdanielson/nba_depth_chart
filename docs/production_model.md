# The production model

The depth chart in service: what it computes, how it was trained, and every learned parameter to the last digit. Written by `scripts/describe.py` from `artifacts/IN_SERVICE.json` and the version's `chart.json` and `provenance.json`; `scripts/promote.py` writes it again when the chart in service changes, so do not edit it by hand. Definitions are in the specification, `docs/depth_chart.pdf` (source `docs/depth_chart.tex`); how the inputs were chosen is in `docs/method.md`.

## In service

| | |
|---|---|
| version | `2026-12-28_pair_net` |
| in service since | 2026-12-28 21:56 UTC |
| decided | a player network and a pair network beside the linear energy of 2026-12-22_last_game, refitted with it (net.py; docs/literature_ideas.md, idea 7, form N2, chosen on 2023-24 under a rule written before scoring): on 2024-25 log loss 1.0768 against 1.1016 (-0.025, 90% interval -0.038 to -0.012), five right 70.9% against 70.8%; with the rotation model's opening law refitted on it, its opening five 1.1796 against 1.2106 from 1 February 2025 and player minutes error -0.24 min (90% -0.45 to -0.03) over 517 games, and Building B0's spread, total and winners level over 260 games; the player network's weights fell to about 1e-8, so the gain is the pair network's; the user's decision of 28 December 2026 |
| weights | `artifacts/chart/2026-12-28_pair_net/chart.json`, sha256 `50ddeb1f232035e0f5930fd5aa89afe09b351ff6e9b64937e115ec21fa25022a` |
| fitted | 2026-12-28 19:24 UTC, code `311e08dea95d` on commit `d574e24` with uncommitted changes |
| environment | Python 3.11.14; numpy 2.4.3, pandas 3.0.1, pyarrow 23.0.1, scipy 1.17.1 |

Charts in service before it:

| version | in service from | reason |
|---|---|---|
| `2026-12-19_replacement` | 2026-12-20 04:03 UTC | first version of this spoke, nothing reads it yet: recent minutes and the replacement history, log loss 1.375 against 1.479 on 2024-25 |
| `2026-12-20_depth_edge` | 2026-12-20 21:05 UTC | the pair's own history (depth edge, conflict, lift) and the start rate in earlier games like tonight's: log loss 1.284 against 1.375 on 2024-25; the user's decision of 20 December 2026 |
| `2026-12-22_last_game` | 2026-12-22 22:31 UTC | the team's last game (who started its second half, the minutes, the margin, starts in a row), shapes of the clock's inputs, terms of the whole five and numbers of its own, with who could play corrected (dnp_reason_out): on 2024-25 log loss 1.102 against 1.229 for 2026-12-20_depth_edge counted the same way and 1.183 for the corrected chart of recent play (-0.082, 90% interval -0.097 to -0.067); most likely five right 70.8%; the user's decision of 22 December 2026 |

## What it computes

For a team's available players $A$ and its opponent $O$, every five $S \subseteq A$ starts with probability

```math
\begin{aligned}
P(S \mid A, O) &= \frac{\exp\bigl(u(S) + \nu(S)\bigr)}{\sum_{B \subseteq A,\ |B| = 5} \exp\bigl(u(B) + \nu(B)\bigr)} \\
u(S) &= \sum_{i \in S} \bigl[\theta_i + v_i(A) + m_i(O)\bigr] + \sum_{i < j \in S} \phi_{ij} + \psi(S) \\
\nu(S) &= \textstyle\sum_{j \in S} \nu_1(j) + \sum_{i < j \in S} \nu_2(i, j)
\end{aligned}
```

```math
\begin{aligned}
\theta_i &= \textstyle\sum_k w^{\text{priority}}_k\, x_{ik} && \text{28 inputs} \\
v_i(A) &= \textstyle\sum_k w^{\text{vacancy}}_k\, z_{ik}(A) && \text{8 inputs} \\
m_i(O) &= \textstyle\sum_k w^{\text{opponent}}_k\, b_{ik}\, (\delta_{O,k} - \bar\delta_k) && \text{3 inputs} \\
\phi_{ij} &= \textstyle\sum_k w^{\text{pair}}_k\, c_{ijk} && \text{7 inputs} \\
\psi(S) &= \textstyle\sum_k w^{\text{five}}_k\, f_k(S) && \text{13 inputs} \\
\nu_1(j) &= \mathbf a^{(1)\top} \tanh\bigl(\mathbf W^{(1)} \tilde{\mathbf r}_j + \mathbf b^{(1)}\bigr) && \text{the player network} \\
\nu_2(i, j) &= \mathbf a^{(2)\top} \tanh\bigl(\mathbf W^{(2)} [\,\tilde{\mathbf r}_i + \tilde{\mathbf r}_j;\ \tilde{\mathbf r}_i \odot \tilde{\mathbf r}_j;\ c^{\mathrm H}_{ij}\,] + \mathbf b^{(2)}\bigr) && \text{the pair network}
\end{aligned}
```

Every five is counted, so none is approximated away, and a five with an unavailable player has probability zero. A player's chance to start is the sum of the probabilities of the fives that hold him; the chances of the available players add up to five. Only differences between players count: there is no intercept. $b_i$ is (guard, big, height) of player $i$ and $\delta_O$ the same of the opponent's available players, weighted by their long start rates. With no opponent known (the forecasts before a team's next game) $m_i$ is left out. $\psi(S)$ scores the five as a whole: its make-up of guards and bigs, how far its height is from that of the team's last five, and how often it started the season's earlier games. $\nu$ is a learned energy beside the linear one $u$ (`net.py`).

The networks' symbols:

- $\mathbf r_j = (x_j, z_j(A), \mathbf 1_{k_j}, h_j)$: player $j$'s 42 inputs. $x_j$ and $z_j(A)$ are his priority and vacancy inputs (the vectors of $x_{ik}$ and $z_{ik}(A)$ above), $\mathbf 1_{k_j}$ is 1 at his listed position step (guard, guard-forward, forward, forward-center, center) and 0 elsewhere, and $h_j$ is his height, scaled (0 with no listed height).
- $\tilde{\mathbf r}_j = (\mathbf r_j - \boldsymbol\mu_r) \oslash \boldsymbol\sigma_r$: the inputs scaled entry by entry by their mean and standard deviation over the available players of the fitted openings (computed once before the fit, not fitted; the table below).
- $c^{\mathrm H}_{ij}$: the last 4 of the pair inputs $c_{ijk}$, the pair's own history (`depth_edge_starters`, `depth_edge_other`, `conflict`, `lift`), unscaled.
- $[\,\cdot\,;\cdot\,;\cdot\,]$ stacks vectors into one, here of 42 + 42 + 4 = 88 entries; $\odot$ and $\oslash$ multiply and divide entry by entry; $\tanh$ acts on each entry.
- The weights, (1) for the player network and (2) for the pair network: $\mathbf W^{(1)}$ is 16 × 42 and $\mathbf b^{(1)}, \mathbf a^{(1)}$ have 16 entries (16 hidden units); $\mathbf W^{(2)}$ is 8 × 88 and $\mathbf b^{(2)}, \mathbf a^{(2)}$ have 8. The bold $\mathbf b$ are not the builds $b_i$.

$\nu_2$ is symmetric in $i$ and $j$; no player, pair or team has a weight of its own. $\nu_1(j)$ is added to player $j$'s own term, so it also counts in the cut of a long list below; $\nu_2$ is added to each five's energy.

Only the weights, the networks and δ̄ are learned from data, once, and every team, player and pair shares them. The inputs are counted, not learned: each player's record and the edges of the team's replacement graph (who has come in for whom during games and who started more often when another was out, who stands behind whom, conflict and lift) are computed again before every game from the earlier games, with the fixed numbers below. No player or pair has a parameter of its own.

## How it was trained

1. **Openings.** Every regular-season team-game of 2018-19 to 2023-24 whose rotation is known in every second and that had five starters: 14,117. For each, the inputs of every available player as they stood before the game, and the five that started. The inputs come from one walk through the games in date order; all rows of a date are written before any result of that date is read. A player was not available if the official inactive list named them or the box score marked them DND, NWT or INACTIVE, or DNP for a reason other than the coach's decision (injury or illness, rest, suspension, personal reasons, a trade). Anyone who played was available (`games.rosters`, `dnp_reason_out` true).
2. **Objective.** All 59 weights at once, by penalised maximum likelihood: minimise Σ_g −log P(S_g | A_g, O_g) + (λ/2)‖w‖², λ = 0.01. The likelihood is exact (every five of every available set) and convex, so the optimum is unique.
3. **Solver.** `scipy.optimize.minimize`, L-BFGS-B, from w = 0 with the exact gradient; maxiter 20000, ftol 1e-13, gtol 1e-08 (the settings in `chart.py`, with the most steps of the form in `scripts/fit.py`); the objective is divided by the number of openings. It converged in 681 steps: the penalised loss per opening at the optimum is 0.9792810.
4. **Networks.** From that chart, its linear weights and the networks' 1,424 weights at once, by the same exact likelihood (`net.fit`): $\mathbf a^{(1)}, \mathbf a^{(2)}, \mathbf b^{(1)}, \mathbf b^{(2)}$ start at zero, so $\nu = 0$ and the fit starts at the chart above, and the entries of $\mathbf W^{(1)}, \mathbf W^{(2)}$ are drawn with seed 0 from normals of mean zero and standard deviation one over the square root of the number of inputs. The objective adds $(\lambda_\nu/2)\|\vartheta\|^2$ over the networks' weights $\vartheta$, $\lambda_\nu$ = 0.01, to that of step 2. The inputs are scaled by the mean and standard deviation of the fitted openings' available players (not iterated). The solver stops at 3,000 steps, the form chosen and confirmed: it had not converged there, after 3,000 steps, at a penalised loss per opening of 0.9353699. Chosen and confirmed as in `docs/literature_ideas.md`, idea 7.
5. **Not iterated.** δ̄ (`opponent_mean`) is the mean over the fitted openings of a team's own projected build: guards, bigs and height of its available players, weighted by their long start rates. It centres the opponent term and is not penalised.
6. **Scored** once on the openings of 2024-25 (below). Later seasons are forecast and not scored.
7. **Reproduce.** The fit is deterministic: on 20 December 2026, refitting the forms of the stored charts of 19 and 20 December returned their weights exactly. With this repository's code:

```python
from nba_depth_chart import chart as C
from nba_depth_chart.build import Inputs
k = C.Chart.load("artifacts/chart/2026-12-28_pair_net/chart.json").constants          # the chart's own numbers
rows, _ = Inputs.read("2025-07-01").walk(dnp_reason_out=True, constants=k); ops = C.openings(rows, k)
chart = C.fit([o for o in ops if o.season <= 2024], constants=k, maxiter=20000)
from nba_depth_chart import net; chart = net.fit([o for o in ops if o.season <= 2024], chart)
```

`scripts/fit.py <new version>` does the same for the full form of the code (28 priority, 8 vacancy, 7 pair and 13 five inputs, with the numbers chosen on 22 December 2026), `--form pair_net` for it with the networks, `--form ensemble` and `--form window_ensemble` for five such fits averaged, without and with the window, and `--form recent_play`, `--form depth_edge` or `--plain` for the earlier forms; it scores the chart and stores it as a new version. `scripts/promote.py` puts a version in service, only when the user decides.

## Learned parameters

59 linear weights, the networks' 1,424 weights, the 3 numbers of δ̄ and the networks' 84 scaling numbers: 1,570 numbers learned from the data. A linear weight multiplies its input in the law above. The inputs overlap, so a weight is the effect of its input with the others held fixed. 'Exact' is the value stored in `chart.json`, to the last digit.

### Priority θ_i: the player's own record, the same whoever else is available (28)

| | name in chart.json | input | weight | exact |
|---:|---|---|---:|---|
| 1 | `start_long_logit` | log-odds of the long start rate (time constant 25 games), the rate kept within 0.01 and 0.99 | +0.083 | `+0.0832775762460846` |
| 2 | `start_short` | short start rate (time constant 5 games) | +0.024 | `+0.023912732439002563` |
| 3 | `minutes_long_48` | long average of minutes a game, divided by 48 | +0.018 | `+0.018198108404204615` |
| 4 | `played_long` | long share of available games in which the player played | +0.008 | `+0.007936169741566131` |
| 5 | `returning` | 1 if the player missed at least one of this team's games since their last available one | -0.011 | `-0.011290725299657084` |
| 6 | `new_team` | 1 if their last available game was for another team | -0.002 | `-0.00224475350572658` |
| 7 | `prev_started` | 1 if they started the team's last game with a complete rotation | +0.026 | `+0.025882712012417014` |
| 8 | `local_rate` | ℓ: the share of this season's available games with the team that they started | +0.021 | `+0.02074783805079751` |
| 9 | `local_rate_x_games` | ℓ · min(n, 10) / 10, where n is the number of games ℓ rests on | -0.004 | `-0.004486377499020909` |
| 10 | `started_last2` | 1 if they started both of the team's last two games this season | +0.042 | `+0.04183033435046503` |
| 11 | `minutes_short_48` | short average of minutes a game, divided by 48 | +0.013 | `+0.012533733398748022` |
| 12 | `game_score_short_10` | game score per 36 minutes, time constant 5 games, pulled toward the league's rate by 60 minutes; divided by 10 | +0.037 | `+0.03722586220356159` |
| 13 | `plus_minus_long_10` | plus-minus per 48 minutes, time constant 25 games, pulled toward zero by 300 minutes; divided by 10 | +0.029 | `+0.02947049003937194` |
| 14 | `plus_minus_short_10` | the same with time constant 5 games; divided by 10 | +0.020 | `+0.019660842098030845` |
| 15 | `promoted_half` | 1 if they did not start the team's last complete game and were on court when its second half began | -0.012 | `-0.012317634888696223` |
| 16 | `pulled_half` | 1 if they started it and were not on court when its second half began | -0.006 | `-0.006367109089321837` |
| 17 | `minutes_starter_10` | for a starter of the last complete game: their minutes in it less the long average, divided by 10 | +0.017 | `+0.016817976535580956` |
| 18 | `minutes_reserve_10` | the same for a player who was available for it and did not start it | -0.068 | `-0.06792771028094284` |
| 19 | `margin_starter_10` | for a starter of the last complete game: the team's margin in its last game, within ±30, divided by 10 | +0.011 | `+0.011356770791058762` |
| 20 | `start_run_log` | for a starter of the last complete game: log(1 + the starts in a row, this season, up to it) | +0.132 | `+0.13212251738946595` |
| 21 | `returning_x_start_long_logit` | returning × the log-odds of the long start rate | +0.034 | `+0.034285292493959056` |
| 22 | `returning_x_minutes_short_48` | returning × the short average of minutes / 48 | +0.002 | `+0.002100088049864258` |
| 23 | `new_team_x_minutes_long_48` | new_team × the long average of minutes / 48 | -0.002 | `-0.002152461374411558` |
| 24 | `start_long_logit_above_-2` | the log-odds of the long start rate above −2 (zero below) | +0.043 | `+0.04254865026931458` |
| 25 | `start_long_logit_above_0` | the log-odds of the long start rate above 0 | +0.052 | `+0.05220112091651275` |
| 26 | `start_long_logit_above_2` | the log-odds of the long start rate above 2 | +0.040 | `+0.039596108354806835` |
| 27 | `minutes_long_48_above_0.25` | the long average of minutes / 48 above 0.25 (12 minutes) | +0.016 | `+0.015875991548193934` |
| 28 | `minutes_long_48_above_0.5` | the long average of minutes / 48 above 0.5 (24 minutes) | +0.006 | `+0.005629219593071988` |

### Vacancy v_i(A): who steps in for tonight's missing starters (8)

| | name in chart.json | input | weight | exact |
|---:|---|---|---:|---|
| 1 | `place_open` | o_j | -0.020 | `-0.019931486786162068` |
| 2 | `fills_missing` | o_j · log of the mean over D of fill(i → j): how often j has taken their place | +0.023 | `+0.023344033265752222` |
| 3 | `filled_by_missing` | o_j · log of the mean over D of fill(j → i): how often they have taken j's place | +0.007 | `+0.007495775389430806` |
| 4 | `starts_gained_missing` | sum over D of gain(i → j): how much more often j started the games they missed | +0.010 | `+0.00980984740782911` |
| 5 | `starts_gained_returning` | sum over the players back from an absence of their short start rate × gain(i → j): what j may give back | +0.026 | `+0.025640710942261433` |
| 6 | `starts_like_context` | n / (n + 1) · (k / n − ℓ_j): how much more often j started the season's earlier games with the same core players available | +0.004 | `+0.003536115008173818` |
| 7 | `first_game_back` | a starter's first game back: starts / (games + 1) over their last ten available games before the absence | -0.006 | `-0.006093036639879337` |
| 8 | `behind_missing` | sum over D of apart · fill · plays_more (i → j): how far j stands directly behind the missing | -0.009 | `-0.008585562927844504` |

### Opponent m_i(O): position and height against the opponent's projected starters (3)

| | name in chart.json | input | weight | exact |
|---:|---|---|---:|---|
| 1 | `guard_x_guards` | 1 for a guard (either guard step) × the opponent's projected guards less δ̄₁ | +0.026 | `+0.026382741945219758` |
| 2 | `big_x_bigs` | 1 for a big (either big step) × the opponent's projected bigs less δ̄₂ | +0.044 | `+0.04426574670140322` |
| 3 | `height_x_height` | the player's scaled height × the opponent's projected height less δ̄₃ | +0.113 | `+0.11303181492819006` |

δ̄ (`opponent_mean`):

| | of | value | exact |
|---:|---|---:|---|
| 1 | guards | 0.4993 | `+0.49933169095641267` |
| 2 | bigs | 0.2170 | `+0.21702072693111774` |
| 3 | height | 0.1535 | `+0.15350047876543646` |

### Competition φ_ij: two players of one five, summed over the ten pairs (7)

| | name in chart.json | input | weight | exact |
|---:|---|---|---:|---|
| 1 | `same_position` | 1 for two players at one listed position | -0.046 | `-0.04559667742509926` |
| 2 | `two_bigs` | 1 for two bigs | -0.203 | `-0.20313087402457655` |
| 3 | `two_guards` | 1 for two guards | -0.143 | `-0.1431141772922821` |
| 4 | `depth_edge_starters` | the depth edge of two players who both started the team's last game | +0.026 | `+0.02568412957218605` |
| 5 | `depth_edge_other` | the depth edge of any other pair | -0.369 | `-0.36942534229441365` |
| 6 | `conflict` | closeness of their positions × (apart_ij + apart_ji): alike, and seldom on court together | -0.347 | `-0.34666866926912593` |
| 7 | `lift` | log of (seconds together + 150) / (seconds together expected from their minutes + 150) | +0.092 | `+0.09228837132538394` |

### Five ψ(S): the five as a whole (13)

| | name in chart.json | input | weight | exact |
|---:|---|---|---:|---|
| 1 | `height_change` | −(the five's summed scaled height less that of the team's last five)²; zero unless all of the last five are listed | +0.076 | `+0.07562115436832335` |
| 2 | `times_started` | log(1 + the times this five started the season's earlier complete games) | +0.116 | `+0.11580136850606822` |
| 3 | `makeup_g3_b1` | 1 for a five of 3 guards and 1 big (either guard step, either big step), against two guards and a big | +0.022 | `+0.021757853554598` |
| 4 | `makeup_g2_b2` | 1 for a five of 2 guards and 2 bigs (either guard step, either big step), against two guards and a big | -0.110 | `-0.11043929927585898` |
| 5 | `makeup_g3_b2` | 1 for a five of 3 guards and 2 bigs (either guard step, either big step), against two guards and a big | +0.069 | `+0.06901247658193896` |
| 6 | `makeup_g4_b1` | 1 for a five of 4 guards and 1 big (either guard step, either big step), against two guards and a big | +0.018 | `+0.018166380035575715` |
| 7 | `makeup_g2_b0` | 1 for a five of 2 guards and 0 bigs (either guard step, either big step), against two guards and a big | +0.005 | `+0.0046681963053423715` |
| 8 | `makeup_g3_b0` | 1 for a five of 3 guards and 0 bigs (either guard step, either big step), against two guards and a big | -0.135 | `-0.13492479942155042` |
| 9 | `makeup_g1_b1` | 1 for a five of 1 guard and 1 big (either guard step, either big step), against two guards and a big | -0.012 | `-0.011907173919173024` |
| 10 | `makeup_g1_b2` | 1 for a five of 1 guard and 2 bigs (either guard step, either big step), against two guards and a big | -0.067 | `-0.06710301279585487` |
| 11 | `makeup_g4_b0` | 1 for a five of 4 guards and 0 bigs (either guard step, either big step), against two guards and a big | -0.033 | `-0.033115345716974005` |
| 12 | `makeup_g2_b3` | 1 for a five of 2 guards and 3 bigs (either guard step, either big step), against two guards and a big | +0.018 | `+0.017773693708049407` |
| 13 | `makeup_other` | 1 for any other make-up | -0.067 | `-0.06745982995289548` |

### Networks (1,424)

In `chart.json` under `net`; the symbols are those of "What it computes". The scaling of $\mathbf r_j$: `mean` is $\boldsymbol\mu_r$ and `scale` is $\boldsymbol\sigma_r$:

| | input | meaning | mean | scale |
|---:|---|---|---|---|
| 1 | `start_long_logit` | log-odds of the long start rate (time constant 25 games), the rate kept within 0.01 and 0.99 | `-0.58084346544218` | `+2.6437554659902056` |
| 2 | `start_short` | short start rate (time constant 5 games) | `+0.40073055268982144` | `+0.32469187653153053` |
| 3 | `minutes_long_48` | long average of minutes a game, divided by 48 | `+0.40069115713773107` | `+0.20293640685277106` |
| 4 | `played_long` | long share of available games in which the player played | `+0.849743868719056` | `+0.19834480902304752` |
| 5 | `returning` | 1 if the player missed at least one of this team's games since their last available one | `+0.057829759584145546` | `+0.23342124687038654` |
| 6 | `new_team` | 1 if their last available game was for another team | `+0.007379156425685793` | `+0.08558448735700225` |
| 7 | `prev_started` | 1 if they started the team's last game with a complete rotation | `+0.3715173602282679` | `+0.48321031785070717` |
| 8 | `local_rate` | ℓ: the share of this season's available games with the team that they started | `+0.3701011484187886` | `+0.425180792876605` |
| 9 | `local_rate_x_games` | ℓ · min(n, 10) / 10, where n is the number of games ℓ rests on | `+0.34294002679202756` | `+0.40615692375039264` |
| 10 | `started_last2` | 1 if they started both of the team's last two games this season | `+0.31958075543125125` | `+0.46631416039971596` |
| 11 | `minutes_short_48` | short average of minutes a game, divided by 48 | `+0.40043882840814266` | `+0.17040619591117104` |
| 12 | `game_score_short_10` | game score per 36 minutes, time constant 5 games, pulled toward the league's rate by 60 minutes; divided by 10 | `+1.3180717043996395` | `+0.2463587946220091` |
| 13 | `plus_minus_long_10` | plus-minus per 48 minutes, time constant 25 games, pulled toward zero by 300 minutes; divided by 10 | `-0.02019306683045122` | `+0.347347497040722` |
| 14 | `plus_minus_short_10` | the same with time constant 5 games; divided by 10 | `-0.001063784177440124` | `+0.1859433628948508` |
| 15 | `promoted_half` | 1 if they did not start the team's last complete game and were on court when its second half began | `+0.007006243466960477` | `+0.08340956791309352` |
| 16 | `pulled_half` | 1 if they started it and were not on court when its second half began | `+0.004333700596095715` | `+0.0656880478872554` |
| 17 | `minutes_starter_10` | for a starter of the last complete game: their minutes in it less the long average, divided by 10 | `+0.1005485762986663` | `+0.38775624948334364` |
| 18 | `minutes_reserve_10` | the same for a player who was available for it and did not start it | `-0.0946041738913074` | `+0.5390107653986803` |
| 19 | `margin_starter_10` | for a starter of the last complete game: the team's margin in its last game, within ±30, divided by 10 | `+0.0029804785716303723` | `+0.8557440422842607` |
| 20 | `start_run_log` | for a starter of the last complete game: log(1 + the starts in a row, this season, up to it) | `+0.9846314794896401` | `+1.4442871630368865` |
| 21 | `returning_x_start_long_logit` | returning × the log-odds of the long start rate | `-0.03272783457055474` | `+0.6918572206425491` |
| 22 | `returning_x_minutes_short_48` | returning × the short average of minutes / 48 | `+0.02133363828725295` | `+0.09693184802326124` |
| 23 | `new_team_x_minutes_long_48` | new_team × the long average of minutes / 48 | `+0.0024358117947927602` | `+0.03270633958527738` |
| 24 | `start_long_logit_above_-2` | the log-odds of the long start rate above −2 (zero below) | `+1.8714300810709033` | `+2.191790188466944` |
| 25 | `start_long_logit_above_0` | the log-odds of the long start rate above 0 | `+0.9142850934076777` | `+1.4381700931276649` |
| 26 | `start_long_logit_above_2` | the log-odds of the long start rate above 2 | `+0.3259646698227423` | `+0.6325134048134029` |
| 27 | `minutes_long_48_above_0.25` | the long average of minutes / 48 above 0.25 (12 minutes) | `+0.18120839298213118` | `+0.16350260285469148` |
| 28 | `minutes_long_48_above_0.5` | the long average of minutes / 48 above 0.5 (24 minutes) | `+0.043958507329456796` | `+0.0701123970797765` |
| 29 | `place_open` | o_j | `+0.16448851597593017` | `+0.370718281297508` |
| 30 | `fills_missing` | o_j · log of the mean over D of fill(i → j): how often j has taken their place | `-0.4044820520886477` | `+0.9985744385069246` |
| 31 | `filled_by_missing` | o_j · log of the mean over D of fill(j → i): how often they have taken j's place | `-0.3149904283793415` | `+0.770459021058448` |
| 32 | `starts_gained_missing` | sum over D of gain(i → j): how much more often j started the games they missed | `+0.010894565382515294` | `+0.09317683310526802` |
| 33 | `starts_gained_returning` | sum over the players back from an absence of their short start rate × gain(i → j): what j may give back | `+0.016337802962533697` | `+0.1245030454804975` |
| 34 | `starts_like_context` | n / (n + 1) · (k / n − ℓ_j): how much more often j started the season's earlier games with the same core players available | `+0.001267251129116315` | `+0.09753514073676346` |
| 35 | `first_game_back` | a starter's first game back: starts / (games + 1) over their last ten available games before the absence | `+0.015806424273243493` | `+0.10512234106150564` |
| 36 | `behind_missing` | sum over D of apart · fill · plays_more (i → j): how far j stands directly behind the missing | `+0.015711944329500068` | `+0.048563506790237285` |
| 37 | `PG` | 1 if he is listed as a point guard | `+0.37056812724242166` | `+0.48295692387073896` |
| 38 | `SG` | 1 if listed as a shooting guard | `+0.13275136310986807` | `+0.33930581884506383` |
| 39 | `SF` | 1 if listed as a small forward | `+0.2925502161200102` | `+0.45493360742906347` |
| 40 | `PF` | 1 if listed as a power forward | `+0.11660875215413735` | `+0.32095350297989406` |
| 41 | `C` | 1 if listed as a center | `+0.08752154137356273` | `+0.2825978081466974` |
| 42 | `height` | height, scaled | `+0.10274967661189872` | `+0.9949501654934956` |

The penalty has taken the player network's output weights $\mathbf a^{(1)}$ to at most 2e-08 in size, so its part of a player's score is under 3e-07: it adds nothing, and the gain over the linear chart is the pair network's.

**Player network** (42 inputs, 16 hidden units). `player.W` is $\mathbf W^{(1)\top}$: a row for each input and a number for each hidden unit. Then `player.b` $= \mathbf b^{(1)}$ and `player.a` $= \mathbf a^{(1)}$:

```text
start_long_logit               -6.977104508787004e-10 +6.371763333319868e-10 +4.2379459032100767e-10 -5.436391147327722e-10 +3.012757520701355e-10 +4.1469928247119246e-12 +3.1526044186173675e-10 +4.376362725618446e-10 +3.171183049493612e-10 -4.2737360638888296e-10 +3.3136289813696124e-10 -1.003644397423066e-10 +3.5462187979479336e-10 +3.26602250508235e-10 -7.369205921980743e-10 -3.2072176344871733e-10
start_short                    -1.8134915837196347e-10 +2.236878731873501e-10 +5.903391699626162e-10 -1.5716333474420383e-10 -1.50557469538495e-10 +4.356302625256287e-11 -1.9003753294875457e-10 -3.955931420492458e-11 -8.415579616471619e-11 +1.309099296267471e-10 -1.3705057115437753e-10 +4.045756551127665e-11 -4.922572093347311e-11 -1.3781966209089722e-10 -8.780821313203476e-11 -6.406803842891631e-10
minutes_long_48                +7.73487561980296e-09 -7.77193669077483e-09 -1.382624324496596e-08 +7.46990037568624e-09 -3.7429302324096164e-09 +8.419612388004544e-11 -2.7971640099690702e-09 -4.803771533032358e-09 -3.892387662255724e-09 +4.5428642289014344e-09 -3.926796448511287e-09 +1.0648288546455007e-09 -5.137792128592123e-09 -3.880488299790324e-09 +7.092012614967275e-09 +6.230000232388176e-09
played_long                    +1.407748406736493e-09 -1.32707787848936e-09 -4.199826742464105e-09 +1.2530006573689597e-09 -6.194900915201918e-10 +2.8640348939198e-11 -4.91663731722375e-10 -7.82974322752888e-10 -6.180136400542774e-10 +7.747074216383044e-10 -6.903725731593421e-10 +1.4412729185145344e-10 -9.11500450760346e-10 -6.837474833861711e-10 +1.1754847927079387e-09 +7.207221285067652e-10
returning                      -3.9493052272714855e-09 +3.709529575028679e-09 +8.927326241225846e-09 -3.4898382203590542e-09 +1.871078142833685e-09 -1.1429723933812043e-10 +1.4794672223560745e-09 +2.3357839346940753e-09 +1.9372216671141933e-09 -2.210828675452616e-09 +2.0657837690584277e-09 -5.919056511705118e-10 +2.4537933094188677e-09 +1.963676382081057e-09 -3.709396546603519e-09 -2.7580553185153966e-09
new_team                       +1.4355524534960913e-09 -1.669979611523582e-09 -2.1885688653117237e-09 +1.6683081311087686e-09 -9.78581729566282e-10 +3.803327913819201e-11 -7.108721136904235e-10 -9.444266103911665e-10 -9.651636803823748e-10 +1.1079864481655141e-09 -9.278355265621007e-10 +3.1466476733596043e-10 -1.1251246170768203e-09 -9.407562623084287e-10 +1.3147504788504374e-09 +2.8980797600822174e-09
prev_started                   +1.0946874205665608e-09 -1.1169517797468319e-09 -3.2030630597844796e-09 +1.0292457373801837e-09 -7.5287071940076e-10 +6.117248617943614e-11 -6.395213968914736e-10 -9.411986597736042e-10 -7.127154522650481e-10 +8.218373892856411e-10 -8.185067972394276e-10 +2.6993913961224244e-10 -9.601961972071395e-10 -7.90295854024093e-10 +1.1551435486216287e-09 +9.971792037223698e-10
local_rate                     +2.562047026582631e-09 -2.4626541211568867e-09 -3.7074403253909035e-09 +2.3403718015547716e-09 -1.1243605747309728e-09 +4.307623697805499e-11 -9.133558561443547e-10 -1.4875952839278603e-09 -1.1831695144502632e-09 +1.470311218546582e-09 -1.2624187463450527e-09 +2.87802947684208e-10 -1.6474085703757644e-09 -1.2613305802478687e-09 +2.358856211982234e-09 +1.6426838914613979e-09
local_rate_x_games             -2.869009823628848e-09 +2.8802337067074525e-09 +4.551897840019467e-09 -2.741122151139214e-09 +1.3198721776599283e-09 +1.727485365259411e-11 +9.441071838063204e-10 +1.7992935567899991e-09 +1.4183179455140665e-09 -1.5591406335134143e-09 +1.330681496266665e-09 -2.820464229077829e-10 +1.889000030736918e-09 +1.3805563204933938e-09 -2.5827298157593575e-09 -2.447169450964599e-09
started_last2                  +8.55386667366837e-10 -7.987593454460331e-10 -1.8261409132510944e-09 +7.712601442977454e-10 -5.269841747460801e-10 +3.589427523411526e-11 -4.31000179736841e-10 -5.880342575562121e-10 -5.237522938198945e-10 +5.687297565302521e-10 -5.243926660892697e-10 +9.690162341170212e-11 -6.13008605602195e-10 -5.293232382861752e-10 +7.835108626353916e-10 +4.272788507437642e-10
minutes_short_48               +2.4180157139755727e-09 -2.4015257786494638e-09 -4.6054837446684595e-09 +2.199645121036241e-09 -1.1130390683853235e-09 +9.337137807205639e-12 -9.242392194905479e-10 -1.546639756392374e-09 -1.1357796673366666e-09 +1.4473575654274794e-09 -1.2134073989025636e-09 +3.5459487947329066e-10 -1.5733706278007505e-09 -1.220753668587895e-09 +2.1705551462508784e-09 +1.2064622843344965e-09
game_score_short_10            +1.0292009838494084e-08 -1.021646628292361e-08 -2.000565902127737e-08 +9.762838906525485e-09 -4.844554858086401e-09 +7.459892527858236e-11 -3.6577658625281485e-09 -6.326914098644138e-09 -5.057785888266296e-09 +5.8916839176504784e-09 -5.1877042724855425e-09 +1.3797362204621116e-09 -6.679967323210483e-09 -5.066443683038775e-09 +9.688540967575917e-09 +6.14802692293953e-09
plus_minus_long_10             +2.871895359625815e-08 -2.8761924870831806e-08 -5.253820800865187e-08 +2.750416204720443e-08 -1.3824198375400966e-08 +4.0353852375538867e-10 -1.0445868812240646e-08 -1.7871756473628046e-08 -1.4264322964301844e-08 +1.652557027649112e-08 -1.4692030574367191e-08 +3.942814149672761e-09 -1.8823305283653643e-08 -1.4298581783703085e-08 +2.6438080183750276e-08 +2.29610530261945e-08
plus_minus_short_10            +3.670082758446367e-08 -3.71273879731235e-08 -6.491095468241087e-08 +3.555858321527699e-08 -1.7499962365318073e-08 +5.382994473040068e-10 -1.3081281517333525e-08 -2.294438530153615e-08 -1.8112735401393534e-08 +2.1166640487624835e-08 -1.8661340287244996e-08 +4.899480364361082e-09 -2.4297179668861856e-08 -1.8223732241859444e-08 +3.3966421127589426e-08 +3.136522921968114e-08
promoted_half                  +3.6677487738482237e-09 -3.6168912889640597e-09 -8.98351972691851e-09 +3.552166953612665e-09 -1.960233349244165e-09 +3.973587816751688e-11 -1.4662912880114002e-09 -2.4722150447131322e-09 -1.9357322769660956e-09 +2.3081666747972838e-09 -2.051912056244627e-09 +5.359299419333234e-10 -2.619048333362533e-09 -1.975925365102775e-09 +3.3939982964125586e-09 +3.2837629793859676e-09
pulled_half                    +1.3671162559730916e-08 -1.410071733032217e-08 -1.8969547867520264e-08 +1.3714980065224534e-08 -6.949047259611427e-09 +1.7929729954011142e-10 -5.157856292043616e-09 -9.142439120788526e-09 -7.219818046522525e-09 +8.463203528427415e-09 -7.437631923170086e-09 +1.8959226190325543e-09 -9.689461622157525e-09 -7.266532494614096e-09 +1.2783732115749851e-08 +1.641168405650504e-08
minutes_starter_10             -1.6878374738430314e-08 +1.7171296670539005e-08 +2.4570393648095584e-08 -1.6486329243633796e-08 +8.223597158823805e-09 -2.6347629777571104e-10 +6.109890113331576e-09 +1.086354717291254e-08 +8.592544947361598e-09 -9.979980389098679e-09 +8.807619822635322e-09 -2.221865987710902e-09 +1.1469023362343791e-08 +8.52307489586223e-09 -1.558972676997757e-08 -1.6190025157694072e-08
minutes_reserve_10             +6.5372816349603945e-09 -6.6949706808100404e-09 -8.52745108266777e-09 +6.37953311966152e-09 -3.144404510840137e-09 +8.584406897491236e-11 -2.32451734037521e-09 -4.139977566123527e-09 -3.1640971451572945e-09 +3.794798970107629e-09 -3.341630105099879e-09 +8.122617649609684e-10 -4.528647512266572e-09 -3.2293094742905774e-09 +6.322634178881456e-09 +7.048008252237375e-09
margin_starter_10              +2.6956235616290663e-08 -2.742752009213606e-08 -4.4507560319811526e-08 +2.6198143426745257e-08 -1.2561626803222881e-08 +3.874322157079763e-10 -9.382836421557868e-09 -1.6693734443765427e-08 -1.3073318179955307e-08 +1.5359466574607367e-08 -1.3502438801483573e-08 +3.4073835366085983e-09 -1.765976719749747e-08 -1.3054776876179223e-08 +2.4741790758781954e-08 +2.4532834544785733e-08
start_run_log                  +3.266851182995103e-09 -3.1996070975055113e-09 -7.568208987539448e-09 +2.987831829288896e-09 -1.6742797525007575e-09 +5.489551069101512e-11 -1.3679769682109626e-09 -2.095988036719034e-09 -1.688599838789528e-09 +1.9419514996472033e-09 -1.7462452368811913e-09 +5.223276620168194e-10 -2.2231072127982374e-09 -1.7622293268952613e-09 +3.0181399560861845e-09 +2.1964952115829648e-09
returning_x_start_long_logit   -1.2782693556068288e-08 +1.3231469321288818e-08 +1.8385462091021556e-08 -1.2682341048061573e-08 +6.192157357901699e-09 -1.9561455643843522e-10 +4.580935387014316e-09 +8.070989180746253e-09 +6.359980072916592e-09 -7.468063210515892e-09 +6.56108871653385e-09 -1.7828347046766612e-09 +8.614948218580892e-09 +6.399026584490546e-09 -1.1689783566722625e-08 -1.3572217295853713e-08
returning_x_minutes_short_48   -7.324040224523135e-09 +7.290790572019386e-09 +1.4578924601470196e-08 -7.173942014096094e-09 +3.472252956500348e-09 -1.2500367625401373e-10 +2.6511537578865015e-09 +4.4940090621329165e-09 +3.5458162193511717e-09 -4.210077123061879e-09 +3.6834519168636037e-09 -1.0299526311530868e-09 +4.7917812154869524e-09 +3.6526196905666007e-09 -6.792450449393499e-09 -7.358607064880237e-09
new_team_x_minutes_long_48     -1.670133633375764e-08 +1.6920365980169737e-08 +2.783599758937779e-08 -1.6156697849323853e-08 +7.677034414719976e-09 -2.8624002525836004e-10 +5.653739037508709e-09 +1.0305648068643155e-08 +7.917541894387336e-09 -9.421283304701135e-09 +8.18462092666147e-09 -2.1806936414517743e-09 +1.0930471672688519e-08 +7.973977214437847e-09 -1.5403730944263244e-08 -1.38202707601512e-08
start_long_logit_above_-2      -1.6625340876437236e-09 +1.6244071803862882e-09 +2.5552585154250205e-09 -1.4456336851107887e-09 +7.298428576554074e-10 +3.439146612190901e-11 +4.997098880976144e-10 +9.003206108875451e-10 +7.694363935095678e-10 -8.288999074425964e-10 +7.732025179702277e-10 -1.5684984121449604e-10 +9.56631556787914e-10 +6.843042051866917e-10 -1.4998485095140357e-09 -7.616649299911124e-10
start_long_logit_above_0       -7.560044130629468e-09 +7.623053609224151e-09 +1.2081192131153431e-08 -7.262454222047307e-09 +3.521007811494145e-09 -1.0292862343337462e-10 +2.6725741858436224e-09 +4.651153363801426e-09 +3.66575839368478e-09 -4.328726561743679e-09 +3.804862239488877e-09 -9.927761738333726e-10 +5.007247181564043e-09 +3.662455715634669e-09 -6.818392724783741e-09 -6.861540661483948e-09
start_long_logit_above_2       -4.2058168270943134e-09 +4.245035878993024e-09 +6.467829235369777e-09 -3.954279232479518e-09 +1.9432672517684485e-09 -4.503271195547719e-11 +1.4290096799489886e-09 +2.6375721015358803e-09 +2.0360052610302082e-09 -2.3942396355032847e-09 +2.1004394938323686e-09 -5.407747926159656e-10 +2.7249189123429668e-09 +1.9570370388392114e-09 -3.802431677313236e-09 -4.154193060884431e-09
minutes_long_48_above_0.25     +6.5837208072105325e-09 -6.594520687761233e-09 -1.1567805141167193e-08 +6.336845201524712e-09 -3.255217236242161e-09 +1.2762960470456394e-10 -2.4127929885181876e-09 -4.182736430974744e-09 -3.2343281047296688e-09 +3.83722986398933e-09 -3.471167375049761e-09 +8.974576452295494e-10 -4.371198082938605e-09 -3.36681467768704e-09 +6.118605740597078e-09 +5.189136427181611e-09
minutes_long_48_above_0.5      +6.075129102682435e-09 -5.99538340692389e-09 -9.31299183723956e-09 +5.787879404066631e-09 -2.9654767881766623e-09 +9.660332747942618e-11 -2.277498427758493e-09 -3.890708137739201e-09 -3.001968198204244e-09 +3.559103215311437e-09 -3.151253155483658e-09 +8.596789172906303e-10 -4.023046702720315e-09 -2.9945060335287824e-09 +5.661700211543123e-09 +4.5937186007340145e-09
place_open                     +5.655999441667873e-09 -5.463564173355426e-09 -7.035754040185027e-09 +5.369842376653869e-09 -2.5543734850876487e-09 +7.096582297571502e-11 -1.8849963832972098e-09 -3.4133662183769975e-09 -2.669340944021026e-09 +3.160137435381756e-09 -2.7233806421219947e-09 +7.83477303686478e-10 -3.665388420097162e-09 -2.7344612816580827e-09 +5.059522411200153e-09 +4.132802104168618e-09
fills_missing                  -2.568360911173922e-09 +2.734648136399365e-09 +3.2005595826643295e-09 -2.5782381322506084e-09 +1.192451223880805e-09 -5.1679591099752184e-11 +8.003215609407997e-10 +1.5675371269924658e-09 +1.2668434619602072e-09 -1.4197378730590261e-09 +1.3014516144792796e-09 -2.9198088328280983e-10 +1.6804217945331268e-09 +1.2565821298556533e-09 -2.314961426006362e-09 -2.6371470028588115e-09
filled_by_missing              -5.059511047159207e-09 +5.0517239655207745e-09 +6.85917483251066e-09 -4.827697990719366e-09 +2.3965907191721144e-09 -1.3993844685810557e-10 +1.7266002028149366e-09 +3.1150713063616534e-09 +2.540658722767021e-09 -2.911189851973243e-09 +2.5030397818426403e-09 -7.05929028586005e-10 +3.3229309873771868e-09 +2.4789300245436455e-09 -4.664409198356925e-09 -4.081524104171167e-09
starts_gained_missing          -2.08546363379892e-08 +2.100089879732147e-08 +3.896248706442088e-08 -1.9774843963884057e-08 +9.719266952975321e-09 -3.0505503375369673e-10 +7.363928234676241e-09 +1.259880014261546e-08 +1.0004919389989205e-08 -1.1692094275438002e-08 +1.0343425805697104e-08 -2.607572866785689e-09 +1.3326476110565577e-08 +1.0052876367517912e-08 -1.915069724042459e-08 -1.767057823740548e-08
starts_gained_returning        +1.0691206833396894e-08 -1.069210551575495e-08 -1.6191534419246323e-08 +1.0381275805467018e-08 -5.645151739441825e-09 +2.460711593156683e-10 -4.3711282674976164e-09 -7.206477578954404e-09 -5.8475883912590005e-09 +6.7011847362798365e-09 -6.006824596067927e-09 +1.6525361603136948e-09 -7.5156980214275e-09 -5.910223760570371e-09 +1.0342091070627025e-08 +8.980611445922958e-09
starts_like_context            -3.663590932042887e-09 +4.009867550693338e-09 +8.258429871266118e-09 -3.6169296930966986e-09 +1.4712627825929568e-09 +2.2200239361275993e-11 +1.2005707536432136e-09 +2.0648889705487223e-09 +1.5264776870126862e-09 -1.8435000196442925e-09 +1.6176417106152886e-09 -4.3763952690081395e-10 +2.184889199559329e-09 +1.5609009802994998e-09 -3.068056368388237e-09 -4.406504752233398e-09
first_game_back                -1.4597652775236179e-08 +1.4874866200290388e-08 +2.5423149054035183e-08 -1.4218283253551047e-08 +6.734900222473578e-09 -2.1272560028935658e-10 +4.938660810730767e-09 +8.89917706051524e-09 +6.922345604242062e-09 -8.161614864489494e-09 +7.136424287625668e-09 -1.7723006558378104e-09 +9.412871350400312e-09 +6.91945975410395e-09 -1.3274920053559985e-08 -1.3474972599775296e-08
behind_missing                 +6.236926235869377e-09 -5.906954970107473e-09 -1.0415446752733642e-08 +5.90711038249385e-09 -3.107467240176807e-09 +6.266284821476562e-11 -2.1475462948176855e-09 -3.901374395740574e-09 -3.1294117129875495e-09 +3.6351383355518755e-09 -3.1326930945394367e-09 +9.132967031228068e-10 -4.205437683026588e-09 -3.1451166464968837e-09 +5.959668021219004e-09 +1.5197777104164178e-09
PG                             +2.2890413488455497e-10 -2.331965586908953e-10 -1.3555525343576241e-09 +2.3049334340261933e-10 -2.1748279525293635e-10 -3.1059338529830605e-11 -1.5868066249722522e-10 -2.967457022072781e-10 -2.872989540861664e-10 +2.8286241180169696e-10 -2.687401187999714e-10 +4.8455414820912305e-11 -3.349228998836169e-10 -2.3469856321637774e-10 +3.016037777803141e-10 +2.3283367657752875e-10
SG                             +2.575139377418367e-09 -2.60501383877026e-09 -3.3215649174812977e-09 +2.4102850565319405e-09 -9.187149504092365e-10 -4.5002239907564047e-11 -7.065751103670433e-10 -1.2657571713783776e-09 -9.434017477579737e-10 +1.0717966500679034e-09 -9.967732034675205e-10 +3.2585051936349797e-10 -1.3720719297712185e-09 -9.211757782865008e-10 +2.233505605666676e-09 +1.9912794143579037e-09
SF                             -5.888523676418057e-09 +5.717449431482605e-09 +9.143848001204734e-09 -5.492442928085603e-09 +2.9438158635488447e-09 -1.2843167042982446e-10 +2.2118323306331208e-09 +3.740799422083244e-09 +2.964536687870324e-09 -3.567854445785185e-09 +3.1326818449153474e-09 -7.520591730919712e-10 +4.0089259175015685e-09 +3.075159656938813e-09 -5.392749475301483e-09 -3.9109168554902155e-09
PF                             +2.8438584872002016e-10 -1.8720293844955045e-10 +1.0034532054066199e-09 +1.480365314543251e-10 -4.353874160376086e-10 +4.8629077379429015e-11 -4.5149296667268135e-10 -4.3855789568382847e-10 -3.951589173920401e-10 +4.4058041473041256e-10 -4.2165537218184497e-10 +1.911989818324001e-10 -3.2292833509626564e-10 -4.4051771271684513e-10 +3.5269227545724275e-10 -1.0866382677209164e-09
C                              +5.531565213697945e-09 -5.630973359683415e-09 -9.526259696551772e-09 +5.243347017646216e-09 -2.779096078722467e-09 +9.992258118208978e-12 -2.080507237656519e-09 -3.5652449913771747e-09 -2.8559797005704264e-09 +3.357841851629079e-09 -2.942741139756957e-09 +7.614144411513014e-10 -3.686374471232744e-09 -2.8345795976587077e-09 +5.138475212462139e-09 +4.779665105427727e-09
height                         +1.6808792103577408e-09 -1.840327599183273e-09 -2.2954601042506763e-09 +1.6722935960990242e-09 -8.158409234822647e-10 +4.865466805431329e-11 -5.660127633079573e-10 -1.1017626860637576e-09 -8.546344803784769e-10 +9.909441978093745e-10 -8.838180086722705e-10 +3.094512922404152e-10 -1.1500767058684054e-09 -8.250978772165598e-10 +1.3570994732313417e-09 +1.540909925936947e-09
b                              +4.212251264197413e-10 -2.7526491330289594e-10 -6.407760327520234e-11 +3.300614202223437e-10 -8.262535598079019e-11 +9.83323895067288e-13 -2.5324407575374556e-11 -1.324287494553071e-10 -2.548036624482534e-11 +1.0750133433385866e-10 -7.166379662121594e-11 +1.7426882430141567e-12 -9.400112338169419e-11 -8.163304791702502e-11 +4.305511535210273e-10 -7.259845942387655e-10
a                              -7.1621987567865326e-09 +6.915396933304155e-09 +1.8217184159264144e-08 -6.206199906766251e-09 +3.1015563841685256e-09 -1.3520683308191029e-10 +2.537675666916893e-09 +3.984390967286684e-09 +3.189086666363791e-09 -3.694739550709673e-09 +3.344131197336693e-09 -8.866026061576719e-10 +4.061012997199404e-09 +3.236802931668933e-09 -6.470971382589067e-09 -8.943109561759932e-10
```

**Pair network** (88 inputs: the sum and the product of the two players' scaled inputs, then the pair's history; 8 hidden units). `pair.P` is $\mathbf W^{(2)\top}$, a row for each input; then `pair.e` $= \mathbf b^{(2)}$ and `pair.c` $= \mathbf a^{(2)}$:

```text
sum start_long_logit               -0.05645696084585236 +0.03073714723084444 -0.05744028828529437 -0.09883775989845735 +0.014837584341529032 +0.02528497636841211 +0.021684314361023884 -0.058526377488325065
sum start_short                    +0.07178388375307253 -0.1302140253459293 -0.1239880724800505 -0.07356723225691905 +0.07071428600165587 -0.08974391236849803 -0.13386859538170554 -0.10676553116649222
sum minutes_long_48                -0.005606978408956212 -0.024776658151983225 -0.025380249304640484 +0.04902461095410801 +0.018545449551344906 +0.019669680632707208 -0.02462819810341949 +0.10440026505412896
sum played_long                    +0.06926966408618836 +0.020297690213033553 -0.028348609666455114 -0.07910563269947697 -0.024149331218594822 +0.05728173611228331 +0.03341347735839697 +0.10091591811784256
sum returning                      -0.002514856117304012 -0.03393605114303292 +0.08120484792048123 +0.05884504931842363 +0.06339266218691754 +0.11133069942913627 -0.08586646691083741 -0.030607720767764884
sum new_team                       -0.0038566597044271313 +0.00823746387132161 -0.04439039633549707 -0.06026741332068011 +0.008915165539002854 +0.058710853648439656 +0.0902651937671336 -0.15025394054867214
sum prev_started                   +0.04293695355044405 -0.12038328532968612 -0.16565268710416328 +0.042894546763198954 -0.021967334442537814 +0.0980137989547051 -0.08141754802434618 -0.04794062352733565
sum local_rate                     +0.008845973113669274 -0.0383138694536958 -0.014037536145856098 -0.21119383189389912 -0.13897367533044794 -0.13127907065846925 -0.11082113150494581 +0.1507985268552548
sum local_rate_x_games             +0.07486748149240871 +0.04235690629679784 +0.12501265339410841 -0.08210394215929691 -0.07431106983335624 +0.020492044050398082 -0.05060370423127303 +0.055432485566537626
sum started_last2                  +0.11145225909200282 -0.10478623841106903 -0.1431300995877898 -0.11407659326164293 -0.05531356940866178 +0.05034902673126053 -0.016554596367137967 -0.025326785770086638
sum minutes_short_48               -0.014382153312453173 +0.05231575366809996 -0.04410410532393371 +0.08418474794073019 +0.05564568016574231 -0.05208622661325056 -0.025112677664847337 +0.15297172685388086
sum game_score_short_10            +0.009979979524108847 -0.04393658268695399 +0.010073168425222987 +0.04944558282892577 +0.12860788372932394 -0.024164832724816582 -0.08899876725641298 +0.03892765983013436
sum plus_minus_long_10             +0.028305460166561613 -0.10704480338025883 -0.08098503459038234 -0.054628026746316116 -0.06216753228572205 +0.005845935225929218 -0.10265604553652986 +0.009645987409073757
sum plus_minus_short_10            +0.030210728936968554 -0.029007575479061572 -0.0046147583827495856 +0.04699825467339016 +0.010849141276878662 -0.06221810468795052 -0.06587339194711436 +0.01942800155410411
sum promoted_half                  -0.05065610904233498 -0.019210685576362376 -0.0013248584853859306 +0.00024408293914520373 -0.023258915145632476 +0.02031231714080833 +0.03616925255471286 -0.02316002368704691
sum pulled_half                    -0.1282429923942791 +0.109309632710297 +0.010278211505060156 +0.015573579349183693 -0.008156177255028391 -0.007916070003550503 -0.0323026880646583 -0.022255497506959064
sum minutes_starter_10             -0.05884041055532236 +0.008215886176084087 -0.04134220131914165 +0.006481147783721596 -0.007696065729052937 +0.07859345526484668 -0.04878762450264511 +0.10413935380147037
sum minutes_reserve_10             -0.1811342408736751 +0.06915886383890986 +0.051398111415209946 -0.00737461280243739 +0.021029720247652244 +0.05870794580821209 +0.09874990747609123 +0.04874925864928064
sum margin_starter_10              -0.0669298800676844 +0.019652134603169086 +0.1719098375951252 +0.057352586957751445 +0.13140968625601493 +0.0341665233744924 +0.11786658523269444 -0.011789663932755734
sum start_run_log                  +0.14248705864341846 -0.1896398249783172 -0.1491546101428043 -0.10825556827880846 +0.02476511815520938 -0.020758916391609192 -0.033521418666055215 -0.07426305036164553
sum returning_x_start_long_logit   +0.050029526733722546 +0.0731078749181277 +0.001246726290661913 +0.054847155539472864 +0.038874095717138624 -0.06818028385402114 -0.03593572421082333 +0.03222120428649905
sum returning_x_minutes_short_48   -0.1613859249766779 -0.06258697290346445 -0.07298794198072936 +0.03605189883631379 -0.009420827867386083 +0.019861153095215862 -0.04999999852950543 +0.017686419365909593
sum new_team_x_minutes_long_48     -0.03932597681875404 -0.0006352478071000097 +0.025801947271477402 -0.05383091905261671 -0.005079153691056395 +0.07067380592800769 +0.08413845260287953 +0.04045800748399709
sum start_long_logit_above_-2      -0.012891994197433731 +0.07457368587132866 +0.0020090178405980995 -0.0595111652395836 +0.001876375635496929 +0.03318222764576151 +0.0006657347597553828 -0.09314582464429257
sum start_long_logit_above_0       +0.0475271639650677 -0.03218326911733743 +0.025645982742301884 -0.10377757611524394 +0.05358229699019781 -0.0059990350459537805 -0.006699347677703123 -0.01782082583844721
sum start_long_logit_above_2       -0.06277416749740254 -0.08949297697757012 +0.07634969390407885 -0.00011834788172264616 +0.07847625874081683 -0.017952778333593062 +0.007761776351800004 -0.021950784534553982
sum minutes_long_48_above_0.25     -0.020816817456362324 -0.002595406820407811 +0.007213826697292183 +0.08263787053426822 +0.013334913531167614 +0.036562637740789695 -0.029421969290653136 +0.07752992974003076
sum minutes_long_48_above_0.5      -0.06339107683520924 -0.06036990337597924 -0.09923332152609776 +0.016105642027857327 -0.05941478459518962 +0.015276936052785912 -0.08562325527668756 +0.06613072809395384
sum place_open                     +0.05191637374213636 +0.008517849602487597 +0.0024166400199136617 -0.11723982160323765 -0.1152695041777474 -0.018138363867836304 +0.13979576576062158 +0.12265372600997503
sum fills_missing                  -0.06301593473799175 +0.010461060639172634 -0.033101071993991135 -0.026860687002543387 +0.0025288541083736188 +0.05323182534996826 -0.009166771683472907 -0.06257303465911879
sum filled_by_missing              +0.04533223611203624 +0.014098680619568173 +0.020770557718521626 -0.07217126488957526 +0.08650423960414326 -0.001318713989311585 +0.09070217290725288 +0.06355699638898578
sum starts_gained_missing          -0.03637049828266158 +0.022187780524024744 -0.10105757958180916 +0.0009546919216664892 -0.017180771472163688 -0.004828227941510206 -0.11538241860195333 -0.009681575935965287
sum starts_gained_returning        +0.14095871185231862 +0.04289093921771401 -0.06830759684607088 +0.04427612067390349 +0.00041997424885717856 -0.0783775261199836 +0.002021803632180597 +0.020613235915167845
sum starts_like_context            -0.04902877037058038 +0.05862295628858882 -0.003495110926556754 -0.15534703486282161 -0.008637725271033757 +0.09009635718595009 -0.07991186626138674 +0.12218863758235748
sum first_game_back                -0.05259274558415479 +0.01817553958227073 -0.0011362307407135925 -0.06554500887131659 -0.044332945383918916 -0.023511667287470995 -0.0665111254180101 -0.03179642838604287
sum behind_missing                 +0.009229541831155012 -0.1221024205441835 +0.08433976946654528 -0.025300557431635524 -0.01889951422374746 -0.14997307740880686 -0.05007106189094254 +0.003248806277612939
sum PG                             -0.01103620503158428 -0.007955341451858281 -0.027068146382087755 +0.0010407116219666777 -0.0025347720471717884 +0.03020439708124589 +0.06566109890510861 -0.011549112839675458
sum SG                             -0.044378121747003126 +0.04735420302178559 +0.014429124735603836 -0.02790975493245661 -0.03190866552763503 +0.008116419745121124 +0.009279360559397216 +0.05950448260119288
sum SF                             +0.022343013864090662 -0.012103090452608205 +0.007555379053773537 -0.026160876488435132 +0.0029700351400202317 -0.0127113260088007 -0.009358862456642273 -0.02354225749293968
sum PF                             -0.022895004779758123 -0.005491348091786902 +0.004896060358518931 +0.06013742002124771 +0.019966954543465056 -0.011768690659754846 -0.02300812369823621 -0.0020685736886166413
sum C                              +0.06217815604415339 -0.0175404736589276 +0.011211195113525443 +0.00554664488504236 +0.015185357561383034 -0.027535101291444708 -0.0821585439845373 -0.011459441706212836
sum height                         +0.04574530539528201 -0.0016897825717918065 -0.06368286762555214 +0.0270871027079117 +0.07614862933444215 +0.04130600963034886 +0.08322367364761697 +0.04114491075904372
product start_long_logit           -0.012445688706507177 +0.050111321885946664 -0.015045764107139002 -0.16338576447037484 +0.027114747345558646 -0.016004406107769115 +0.027548705696245374 -0.002096953568774343
product start_short                +0.05480497567252137 +0.017385329257933412 -0.03758333042667847 -0.011306416735885283 +0.14664511480308284 -0.07638448386402498 +0.001601746939629235 -0.200439008117107
product minutes_long_48            +0.05138907290779976 -0.04979016516294968 -0.03546910360270216 +0.12124273177686962 -0.04146663910196447 +0.006896909973074617 +0.005263018399956603 +0.03789234465577587
product played_long                +0.0397223632601426 +0.007870418051603779 +0.03725634599578001 +0.03985615369331925 +0.006159913631425857 +0.018217793088158192 +0.04074051645212051 +0.04702466829170181
product returning                  +0.062391599679743705 +0.037421227803950935 -0.007390335585324333 -0.049489990732911396 -0.039583274535454425 -0.013299623736148044 +0.011812777785561477 -0.0028626238400075296
product new_team                   -0.003939439445494381 +0.0005716019004780235 +0.04955512253743455 +0.013078077864384903 -0.031929380671731275 +0.00023910892251292166 +0.018522771401994015 +0.024841437198597712
product prev_started               -0.21937170468144165 +0.013251035193780781 -0.2322799846381057 +0.022628334735513192 +0.14185703667042104 +0.14096608268444122 +0.08153736119024238 -0.16795974250247941
product local_rate                 +0.035104778313146984 +0.1897478169024904 -0.010010573840520865 -0.043682856503189316 +0.04538126992017203 -0.18028612834625765 -0.06034040873679551 +0.021414222293376174
product local_rate_x_games         +0.013301961289096755 +0.11648267988351936 -0.10538117630472979 +0.08918988376617323 +0.00036233872205621156 -0.03154649187495748 -0.01608168798747486 +0.045975871348539074
product started_last2              -0.07018792280482017 +0.06857160612042021 -0.014038055692413273 -0.018908151040101455 -0.01422335466840052 -0.135203057310159 -0.017000274127387603 -0.04610740024179478
product minutes_short_48           -0.017516863219582086 -0.007078637819909062 +0.11928669142047998 -0.004365526500248358 +0.05057094128106635 -0.0529377952896357 -0.04458936393886091 +0.09110287179917494
product game_score_short_10        +0.0001387380376437343 +0.0031334054191446215 +0.04502673596333618 -0.01857848073881808 +0.03795421390734785 +0.049748942769184075 -0.0828939123117038 +0.05184052078481624
product plus_minus_long_10         +0.07950912366422448 -0.15047429558335038 +0.0020928137052295477 -0.009587622288146237 -0.005534949389284933 +0.009404881775980397 -0.09333025663428084 +0.009684270086065488
product plus_minus_short_10        -0.02695234968405644 -0.005562128852669698 -0.09536288597341147 -0.008144063879305895 -0.037032868081016704 +0.09352485861094659 -0.0625245226145162 +0.05094918001629212
product promoted_half              +0.003671719246830646 -0.0013865692013251677 -0.009229030437863547 -6.561853243296178e-05 +0.0398703557722006 +0.026472763211841208 +0.008595285108798006 -0.016858381677679207
product pulled_half                +0.004797031212851514 -0.00820275478209037 -0.0025301636861421568 -0.014270053046781505 -0.0029362099424499574 -0.001095001496343641 -2.3471013384914412e-05 -0.0029895392457750507
product minutes_starter_10         +0.02949725877549281 -0.039945959618533596 +0.01742506174745017 +0.03187631906146002 -0.017930479445589367 +0.04525001878476312 +0.02382992663220153 +0.0695303159425018
product minutes_reserve_10         +0.08419758671724366 -0.02897259549689879 -0.04738582913487543 +0.018959926187183895 -0.061776919908485654 +0.030243342826813152 -0.02114619259749447 +0.09537027904444789
product margin_starter_10          -0.021152326676321262 -0.010868803481824356 -0.04315407726953639 +0.06376694468212409 +0.08162517554702368 +0.01891711441694576 -0.04285846348115921 +0.027897175748741416
product start_run_log              -0.051178491082628286 -0.021059984996393458 -0.022190753124251613 -0.05088613660346151 +0.09373033295058958 -0.05495996050292998 +0.09710707457413473 -0.11478044795501915
product returning_x_start_long_logit +0.05140975592846129 -0.08552848902250751 -0.053520463355286554 -0.07009111571193632 -0.038295487774353015 +0.007634666305737153 -0.09944539524547881 -0.04108885413725914
product returning_x_minutes_short_48 -0.027780208184130836 +0.0246309927902349 +0.03445244342663183 -0.05780612948937763 -0.042267871939357465 -0.058175501048308376 +0.018396986624205195 +0.011558225737989751
product new_team_x_minutes_long_48 -0.0010966896566379674 -0.004242556707072273 -0.017054963066449352 +0.00046612125141273206 +0.00739535484853947 -0.05544254050937229 -0.04768021725798693 -0.003483804105626818
product start_long_logit_above_-2  +0.04777446158181205 +0.1270082596105147 +0.04266250991932146 -0.08030194810973972 -0.026784954305370937 +0.012170615233764186 +0.023397621961362736 -0.03779366437718017
product start_long_logit_above_0   +0.014283660096909312 +0.06421010700198089 +0.09650915177580327 -0.06556868103998269 +0.05662895734550344 +0.0593874263731793 -0.06955881160530535 +0.06751560761176141
product start_long_logit_above_2   -0.055976071577295734 -0.06829872657363066 -0.030424230317047087 -0.10391366369377944 +0.04506921705799911 +0.07908536897967512 -0.08607120354881057 +0.02326041469963507
product minutes_long_48_above_0.25 +0.01825091264062595 -0.061875082805774174 -0.056144017475211236 +0.10783480124071017 -0.06508786864663765 -0.01832642274272319 +0.010579577297356485 +0.07085511442007862
product minutes_long_48_above_0.5  -0.1477896941208634 -0.015935807018890132 +0.030350101354435128 +0.06433889528293141 -0.0794516552028635 +0.0547926292874993 -0.09754697267133823 +0.03224148913890841
product place_open                 +0.1295596495632896 +0.07216175465794544 -0.06989546868165719 -0.01202996471559649 +0.09987942792792522 +0.05377852922298059 -0.011599500037711808 -0.07492661110878754
product fills_missing              +0.043654416641963824 -0.020140783734653285 +0.07028295611274499 -0.07483536098873839 -0.028313622755445318 -0.05641652437958233 +0.07673228115745799 +0.15648724166680175
product filled_by_missing          +0.10741962242783294 +0.01928312779892964 -0.02897239970569796 +0.08449075596951292 +0.1344613229647381 -0.0583181551385942 +0.0007975444200281705 +0.024414747844936555
product starts_gained_missing      -0.05616947351823443 -0.0038238857290792657 +0.053094010224837195 +0.0013573129116160087 -0.02874122449802724 -0.008968788026453277 -0.03528444919146586 +0.0306659007643366
product starts_gained_returning    -0.01135569104941794 +0.019192956135246273 -0.00480342728245419 -0.04301132649387981 -0.0407065735783513 +0.010008316945600865 +0.03428315034096942 -0.00047221401231931076
product starts_like_context        +0.12100233391706597 +0.006123600310173245 -0.08737262144911936 -0.02529711837540177 +0.04592802980566717 -0.04307259821658102 -0.04021152358701565 -0.02543222198079802
product first_game_back            -0.0655767959216664 -0.047372316191166025 -0.0023637776545227646 -0.0037394030468256606 +0.03123932208735259 +0.04471373261625393 -0.04610322508105959 +0.0015107068466446135
product behind_missing             +0.056464835974696814 +0.008624299729668246 +0.0023190003561876695 -0.00031208836399142963 -0.11795876992548393 +0.006835873043567477 +0.07560046098959039 +0.0002019617477498622
product PG                         -0.04767057733552092 +0.029483331348565695 -0.002581616349165229 +0.11130497299819532 +0.026279334440262196 -0.03596735555431086 +0.05025768082686304 -0.030297616630155955
product SG                         -0.0058710812714546 +0.12884792149260202 +0.07047357045030264 -0.08061954086994194 -0.0214914935480453 -0.097752159453453 +0.11828739608512702 -0.021006856884051933
product SF                         +0.015439302247507962 -0.047697478854138005 +0.01648614316096893 +0.010524403003950123 -0.0719012804347679 -0.18739353621366828 -0.0012554914352243599 -0.06365677170716888
product PF                         -0.14242309067774997 -0.0021650731992535707 +0.025266048997029604 -0.03092357215491058 -0.02946917487154659 +0.02238305384957568 -0.026926954313956773 -0.03954229445727877
product C                          +0.06253476606681398 -0.028720810109435693 +0.049274751984068284 +0.04939939777376905 -0.005412214520467523 -0.019600269618272447 -0.06454874256336955 -0.003339372298064597
product height                     +0.0848345131823633 +0.07477971967884295 +0.06182696291550198 +0.11895732019237433 +0.07771214858857178 -0.08529018324325457 +0.05819759210972482 -0.16679172272535714
depth_edge_starters                -0.021557290792405724 -0.008491749062752265 -0.015036017929049015 -0.005441281900303862 +0.0025822366528955175 +0.002913025153604884 +0.00678945723611715 +0.003891940933887589
depth_edge_other                   +0.13706693711796275 +0.14486161361883484 +0.13884103683937077 +0.15577023632573683 -0.11165066667299178 +0.11486384193164201 -0.0900478128887561 -0.1430300445585689
conflict                           +0.10616125390357992 +0.02612797669016976 +0.10277974648014031 -0.04899662228059019 -0.13826663519990393 +0.08623750106610474 +0.0010017059956447662 -0.025815887515479044
lift                               +0.11723785616674534 -0.16487187820294147 -0.01783218121517814 -0.14608971313235491 +0.0803848390279975 -0.015836966328210612 -0.06761063117504867 +0.22279981715481367
e                                  +0.047570539288685924 -0.0425129127509449 -0.0423617525599663 -0.16731372743595752 -0.0911310217501426 +0.01286059952502879 -0.04190687614537551 +0.2640298446740091
c                                  -0.5506365363076285 -0.5603091934120791 -0.5680950459505036 -0.561277055828902 +0.49922882775805 -0.5020010358275522 +0.4432623312624112 +0.6292177096795161
```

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
| 2024-25 to 31 January: all | 1,422 | 0.9915 | 72.8% | 4.702 |
| 2024-25 to 31 January: a starter of the last game missing | 393 | 1.9496 | 45.0% | 4.377 |
| 2024-25 to 31 January: all five there, five changed | 303 | 1.7767 | 49.5% | 4.469 |
| 2024-25 to 31 January: all five there, unchanged | 726 | 0.1452 | 97.5% | 4.975 |
| 2024-25 from 1 February: all | 1,038 | 1.1937 | 68.3% | 4.636 |
| 2024-25 from 1 February: a starter of the last game missing | 384 | 1.9298 | 46.4% | 4.362 |
| 2024-25 from 1 February: all five there, five changed | 249 | 1.7545 | 53.0% | 4.494 |
| 2024-25 from 1 February: all five there, unchanged | 405 | 0.1510 | 98.5% | 4.983 |
| 2024-25 season: all | 2,460 | 1.0768 | 70.9% | 4.674 |
| 2024-25 season: a starter of the last game missing | 777 | 1.9398 | 45.7% | 4.369 |
| 2024-25 season: all five there, five changed | 552 | 1.7667 | 51.1% | 4.480 |
| 2024-25 season: all five there, unchanged | 1,131 | 0.1473 | 97.9% | 4.978 |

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

## Who comes in at any change: the every-change law

| | |
|---|---|
| version | `2026-12-29_change_net` |
| in service since | 2026-12-30 15:22 UTC |
| decided | who comes in at any change in regulation, the law of 2026-12-26_starter_copy with two networks beside it (change_net.py; docs/literature_ideas.md, idea 8, form C3, chosen on 2023-24 under a rule written before scoring): a player network on his 28 inputs and his 42 chart inputs, and a network between each entrant and each leaver; on 2024-25 log loss 1.1082 over 47,444 changes, 0.2069 below starter_copy (90% interval 0.2015 to 0.2122), a starter's first exit -0.091; in the rotation model's in-game step from 1 February 2025 the next five's log loss 0.1030 below its best match (0.0966 to 0.1091; starter_copy 0.0504), and over 517 complete games clearly better on 11 of 17 measures (whole-game CRPS -0.20, player minutes error -0.35), clearly worse only on the count of changes (17.49 against 17.41 a game); builds add the entry law's inputs to history_replacements and history_own (x_ columns), change.json sha 852c3b22; the users' decision of 30 December 2026 |
| weights | `artifacts/change/2026-12-29_change_net/change.json`, sha256 `852c3b220cba44d8d04b40469e86d347556714166f3f65d2b99abf233c60306d` |
| fitted | 2026-12-30 05:46 UTC, code `b2aecc731855` on commit `0e0d609` with uncommitted changes, with the walk of the chart `2026-12-28_pair_net` |

At every change in regulation, the set Out leaves the five on court $C$ and as many come in from the bench $B$: every available player off the court, starters who have left included, less those disqualified. Every set $I$ of $|\text{Out}|$ players of $B$ comes in with probability

```math
\begin{aligned}
P(\text{In} = I \mid \text{Out}, C, B, \text{the game so far}) &= \frac{\exp S(I)}{\sum_{I' \subseteq B,\ |I'| = |\text{Out}|} \exp S(I')} \\
S(I) &= \sum_{j \in I} s_j + \sum_{j < j' \in I} q_{jj'}^\top \Bigl(v + \sum_{r \in R} v_r\Bigr) \\
s_j &= x_j^\top \Bigl(w + \sum_{r \in R} w_r + \text{started}_j\, u\Bigr)
\end{aligned}
```

In this section $x_j$ is bench player $j$'s 28 inputs (not the chart's $x_{ik}$): the entry law's 13, counted before the game, 8 of the game so far, 3 of his fouls and 4 of the score. $R$ is the set of regimes the change is of, read from what is known at the change: `first` (a starter leaves the court for the first time, not at the start of a period), `ps` (the start of a period), `bench` (only players who did not start leave) and `both` (starters and players who did not start leave together). $w$ and $v$ are shared; each regime has its copies $w_r$ and $v_r$; $u$ is a copy for a bench player who started the game. $q_{jj'}$ is the stay inputs between two who come in together (lift, conflict, two bigs, two guards). Definitions: the specification, "Who comes in during a game", and `change.py`.

The 188 weights are learned once, by penalised maximum likelihood over every set that could have come in (ridge λ = 0.001 on the shared weights and 1e-05 on the copies), with `scipy.optimize.minimize`, L-BFGS-B, from zero with the exact gradient, from the 267,372 changes of 2018-19 to 2023-24; it did not report convergence in 1500 steps. `scripts/fit_change.py` fits and stores a version. The nightly tables give its scores by block of weights (`leave_score_<b>`, `stay_score_<b>`, `own_score_<b>`, `together_score_<b>`), for every played game as they stood before it (`history_replacements`, `history_own`) and for each team's next game (`entries`): at a change a reader sums the blocks that hold, and counts the inputs of the game itself.

Log loss: the mean of −log P of the set that came in. Set right: the most likely set is the one that came in.

| scored on | changes | log loss | set right |
|---|---:|---:|---:|
| 2023-24, fitted to 2018-19 to 2022-23 | 46,052 | 1.0935 | 62.8% |
| 2024-25, fitted to 2018-19 to 2023-24 | 47,444 | 1.1082 | 61.6% |

### Learned parameters (188)

| | name in change.json | weight | exact |
|---:|---|---:|---|
| 1 | `fill` | -0.329 | `-0.3287755727306468` |
| 2 | `near` | +0.215 | `+0.21488470886071895` |
| 3 | `apart` | +0.067 | `+0.06690326978076933` |
| 4 | `plays_less` | +0.057 | `+0.056730626835624194` |
| 5 | `edge` | -0.023 | `-0.023494587115268747` |
| 6 | `lift` | -0.024 | `-0.02410545852416993` |
| 7 | `conflict` | +0.056 | `+0.0560508901414163` |
| 8 | `bigs` | -0.162 | `-0.1618157719032485` |
| 9 | `guards` | -0.021 | `-0.020924809955731358` |
| 10 | `minutes_long_48` | -0.011 | `-0.010669614792694048` |
| 11 | `start_long_logit` | -0.075 | `-0.07499372595818324` |
| 12 | `played_long` | -0.026 | `-0.02637650325501371` |
| 13 | `minutes_short_48` | -0.044 | `-0.044497067041765` |
| 14 | `started` | -0.018 | `-0.018238393922144384` |
| 15 | `played` | -0.023 | `-0.02256268396880362` |
| 16 | `log_rest` | -0.042 | `-0.0422912868065908` |
| 17 | `budget_left` | +0.020 | `+0.019598515491786817` |
| 18 | `swap_back` | +0.180 | `+0.18045080593387858` |
| 19 | `late_starter` | -0.008 | `-0.00771549468188767` |
| 20 | `ps_started` | -0.006 | `-0.0056832996190055345` |
| 21 | `ps_played` | -0.049 | `-0.04899585194295081` |
| 22 | `fouls6` | -0.031 | `-0.031317172512398725` |
| 23 | `foul_trouble` | +0.002 | `+0.002360349458842362` |
| 24 | `five_fouls` | +0.031 | `+0.03093144823702308` |
| 25 | `gap_started` | -0.071 | `-0.0706681987594318` |
| 26 | `gap_late_started` | +0.019 | `+0.0186381796956206` |
| 27 | `gap_late_minutes` | -0.034 | `-0.0336462301508759` |
| 28 | `close_q4_started` | -0.114 | `-0.11356806277290936` |
| 29 | `first:fill` | +0.143 | `+0.1429235723113647` |
| 30 | `first:near` | +0.200 | `+0.2000649318772861` |
| 31 | `first:apart` | -0.827 | `-0.8267572925402672` |
| 32 | `first:plays_less` | -0.005 | `-0.005035326668488078` |
| 33 | `first:edge` | +3.763 | `+3.7628142365023627` |
| 34 | `first:lift` | +0.062 | `+0.06212573661143129` |
| 35 | `first:conflict` | +0.062 | `+0.06248076664402412` |
| 36 | `first:bigs` | -0.166 | `-0.1664751208941479` |
| 37 | `first:guards` | -0.167 | `-0.16729660697447374` |
| 38 | `first:minutes_long_48` | +0.264 | `+0.26380708275080866` |
| 39 | `first:start_long_logit` | +0.119 | `+0.11851464159912521` |
| 40 | `first:played_long` | -1.380 | `-1.3802063774542217` |
| 41 | `first:minutes_short_48` | -0.814 | `-0.8136996846535195` |
| 42 | `first:started` | -1.822 | `-1.8221197569969063` |
| 43 | `first:played` | -4.887 | `-4.88691978110917` |
| 44 | `first:log_rest` | +7.019 | `+7.0188931259472565` |
| 45 | `first:budget_left` | +2.435 | `+2.435386151792618` |
| 46 | `first:swap_back` | +0.128 | `+0.12767929217781288` |
| 47 | `first:late_starter` | +1.926 | `+1.9257788010205927` |
| 48 | `first:ps_started` | +0.000 | `+0.0` |
| 49 | `first:ps_played` | +0.000 | `+0.0` |
| 50 | `first:fouls6` | -0.118 | `-0.11841562229703043` |
| 51 | `first:foul_trouble` | -0.251 | `-0.251118255064076` |
| 52 | `first:five_fouls` | +0.000 | `+0.0` |
| 53 | `first:gap_started` | -0.468 | `-0.4678443756287397` |
| 54 | `first:gap_late_started` | +1.316 | `+1.3160471560662617` |
| 55 | `first:gap_late_minutes` | +2.229 | `+2.2293890235650116` |
| 56 | `first:close_q4_started` | +0.045 | `+0.04511346893817205` |
| 57 | `ps:fill` | +0.024 | `+0.02367796392533088` |
| 58 | `ps:near` | -0.082 | `-0.08173360385303956` |
| 59 | `ps:apart` | +0.159 | `+0.1587648054514718` |
| 60 | `ps:plays_less` | -0.081 | `-0.08142309481714372` |
| 61 | `ps:edge` | +2.476 | `+2.475545134933488` |
| 62 | `ps:lift` | +0.347 | `+0.3473311819110053` |
| 63 | `ps:conflict` | -0.107 | `-0.10654690686312171` |
| 64 | `ps:bigs` | +0.100 | `+0.10029652195722531` |
| 65 | `ps:guards` | -0.073 | `-0.07329752609306002` |
| 66 | `ps:minutes_long_48` | -0.175 | `-0.17477545001849887` |
| 67 | `ps:start_long_logit` | +0.071 | `+0.0714525517510594` |
| 68 | `ps:played_long` | -0.127 | `-0.12661082123385223` |
| 69 | `ps:minutes_short_48` | -1.015 | `-1.0152082950983843` |
| 70 | `ps:started` | -0.808 | `-0.8078251417977904` |
| 71 | `ps:played` | -0.589 | `-0.589446103511567` |
| 72 | `ps:log_rest` | -0.254 | `-0.25431211372554813` |
| 73 | `ps:budget_left` | +2.505 | `+2.5050875713958316` |
| 74 | `ps:swap_back` | +0.040 | `+0.03993423370000809` |
| 75 | `ps:late_starter` | +5.552 | `+5.55167038626208` |
| 76 | `ps:ps_started` | -0.808 | `-0.8078251417977904` |
| 77 | `ps:ps_played` | -0.589 | `-0.589446103511567` |
| 78 | `ps:fouls6` | -0.149 | `-0.1492146562969727` |
| 79 | `ps:foul_trouble` | -0.512 | `-0.5123795679783052` |
| 80 | `ps:five_fouls` | -1.280 | `-1.2801150377909067` |
| 81 | `ps:gap_started` | +1.047 | `+1.0474912665038678` |
| 82 | `ps:gap_late_started` | -1.594 | `-1.5939668811002423` |
| 83 | `ps:gap_late_minutes` | +0.749 | `+0.749084139933088` |
| 84 | `ps:close_q4_started` | -2.358 | `-2.3578411892921105` |
| 85 | `bench:fill` | +0.021 | `+0.021016824354576254` |
| 86 | `bench:near` | -0.446 | `-0.44556172284309004` |
| 87 | `bench:apart` | +0.041 | `+0.04149590748101159` |
| 88 | `bench:plays_less` | +0.031 | `+0.030809872840930695` |
| 89 | `bench:edge` | +0.195 | `+0.1951182788608695` |
| 90 | `bench:lift` | +0.063 | `+0.06287249647263063` |
| 91 | `bench:conflict` | -0.069 | `-0.0689530849008636` |
| 92 | `bench:bigs` | -0.015 | `-0.015425911662950731` |
| 93 | `bench:guards` | -0.001 | `-0.0006719306713423625` |
| 94 | `bench:minutes_long_48` | +0.952 | `+0.9516741379374674` |
| 95 | `bench:start_long_logit` | -0.008 | `-0.008346163939718617` |
| 96 | `bench:played_long` | +0.152 | `+0.1518094087220138` |
| 97 | `bench:minutes_short_48` | +0.526 | `+0.5261903175006073` |
| 98 | `bench:started` | +1.073 | `+1.0730464385588836` |
| 99 | `bench:played` | -0.442 | `-0.4420765648763772` |
| 100 | `bench:log_rest` | -0.543 | `-0.5426907353183686` |
| 101 | `bench:budget_left` | +0.061 | `+0.06092614074981694` |
| 102 | `bench:swap_back` | +0.004 | `+0.003778780241066311` |
| 103 | `bench:late_starter` | -0.610 | `-0.6102968272706664` |
| 104 | `bench:ps_started` | +0.000 | `+0.0` |
| 105 | `bench:ps_played` | +0.000 | `+0.0` |
| 106 | `bench:fouls6` | -0.007 | `-0.007191054098895415` |
| 107 | `bench:foul_trouble` | -0.075 | `-0.07518618840400823` |
| 108 | `bench:five_fouls` | +0.113 | `+0.11277121931366878` |
| 109 | `bench:gap_started` | +0.239 | `+0.23905974685703316` |
| 110 | `bench:gap_late_started` | -0.145 | `-0.14483228160507186` |
| 111 | `bench:gap_late_minutes` | -0.838 | `-0.8381767398297646` |
| 112 | `bench:close_q4_started` | -0.631 | `-0.6310728720115137` |
| 113 | `both:fill` | +0.044 | `+0.044405771601633046` |
| 114 | `both:near` | -0.392 | `-0.3919610210722831` |
| 115 | `both:apart` | +0.184 | `+0.18403014046425606` |
| 116 | `both:plays_less` | +0.081 | `+0.08112883636799446` |
| 117 | `both:edge` | -0.106 | `-0.10638299949205139` |
| 118 | `both:lift` | +0.013 | `+0.012749139785792497` |
| 119 | `both:conflict` | -0.076 | `-0.07632628001827245` |
| 120 | `both:bigs` | -0.089 | `-0.08911417244338632` |
| 121 | `both:guards` | -0.060 | `-0.059672777081457094` |
| 122 | `both:minutes_long_48` | +0.301 | `+0.3010141820326494` |
| 123 | `both:start_long_logit` | +0.021 | `+0.021468107357213762` |
| 124 | `both:played_long` | -0.229 | `-0.22924782853368625` |
| 125 | `both:minutes_short_48` | +0.165 | `+0.16548140243374226` |
| 126 | `both:started` | +0.499 | `+0.4986607915026504` |
| 127 | `both:played` | +0.015 | `+0.015089066695484982` |
| 128 | `both:log_rest` | -0.871 | `-0.8710467762255988` |
| 129 | `both:budget_left` | -0.225 | `-0.22523084463885282` |
| 130 | `both:swap_back` | +0.022 | `+0.021750719869382814` |
| 131 | `both:late_starter` | -0.345 | `-0.3446940553895329` |
| 132 | `both:ps_started` | +0.000 | `+0.0` |
| 133 | `both:ps_played` | +0.000 | `+0.0` |
| 134 | `both:fouls6` | -0.087 | `-0.08655710347122678` |
| 135 | `both:foul_trouble` | +0.073 | `+0.0731656895571306` |
| 136 | `both:five_fouls` | -0.031 | `-0.0312360336510479` |
| 137 | `both:gap_started` | +0.314 | `+0.3140299876611607` |
| 138 | `both:gap_late_started` | -0.127 | `-0.12659383351594208` |
| 139 | `both:gap_late_minutes` | -0.789 | `-0.7885467310018017` |
| 140 | `both:close_q4_started` | -0.637 | `-0.636759993916808` |
| 141 | `together:lift` | +0.399 | `+0.39889215363535646` |
| 142 | `together:conflict` | -0.366 | `-0.3656832150478025` |
| 143 | `together:bigs` | -0.415 | `-0.4153421493310574` |
| 144 | `together:guards` | -0.515 | `-0.5149092423304727` |
| 145 | `first:together:lift` | -0.216 | `-0.21622507809416244` |
| 146 | `first:together:conflict` | -0.312 | `-0.31213263334479746` |
| 147 | `first:together:bigs` | -1.115 | `-1.1153845231110218` |
| 148 | `first:together:guards` | -0.265 | `-0.264866629066753` |
| 149 | `ps:together:lift` | +0.045 | `+0.04497662766772448` |
| 150 | `ps:together:conflict` | +0.097 | `+0.09674672270247806` |
| 151 | `ps:together:bigs` | -0.696 | `-0.6962684802962424` |
| 152 | `ps:together:guards` | -0.059 | `-0.05938136845194661` |
| 153 | `bench:together:lift` | -0.030 | `-0.029902169551188962` |
| 154 | `bench:together:conflict` | -0.216 | `-0.21602054825226166` |
| 155 | `bench:together:bigs` | -0.213 | `-0.21313497283181426` |
| 156 | `bench:together:guards` | -0.088 | `-0.08832503833018429` |
| 157 | `both:together:lift` | -0.000 | `-0.0004578083785469317` |
| 158 | `both:together:conflict` | -0.075 | `-0.07509585345525553` |
| 159 | `both:together:bigs` | -0.251 | `-0.25086711862909844` |
| 160 | `both:together:guards` | +0.120 | `+0.11992950810415408` |
| 161 | `starter:fill` | +0.099 | `+0.09869033685780047` |
| 162 | `starter:near` | +0.266 | `+0.2662169686204811` |
| 163 | `starter:apart` | +0.195 | `+0.19455804401903462` |
| 164 | `starter:plays_less` | +0.036 | `+0.036289024908285554` |
| 165 | `starter:edge` | +0.336 | `+0.33557680052690864` |
| 166 | `starter:lift` | +0.033 | `+0.033463050435251745` |
| 167 | `starter:conflict` | +0.009 | `+0.009150945990072086` |
| 168 | `starter:bigs` | -0.275 | `-0.27506542522017463` |
| 169 | `starter:guards` | -0.138 | `-0.13826085431825147` |
| 170 | `starter:minutes_long_48` | -0.055 | `-0.05466900256251009` |
| 171 | `starter:start_long_logit` | +0.050 | `+0.049883243116430415` |
| 172 | `starter:played_long` | -1.125 | `-1.1254348621536323` |
| 173 | `starter:minutes_short_48` | -0.121 | `-0.12113340876126986` |
| 174 | `starter:started` | -0.877 | `-0.8774331619107187` |
| 175 | `starter:played` | -0.877 | `-0.8774331619107187` |
| 176 | `starter:log_rest` | +4.109 | `+4.108794957409938` |
| 177 | `starter:budget_left` | -0.060 | `-0.05968851011271365` |
| 178 | `starter:swap_back` | +0.116 | `+0.11602176575817154` |
| 179 | `starter:late_starter` | -1.162 | `-1.162268904192884` |
| 180 | `starter:ps_started` | -0.808 | `-0.8078251417977649` |
| 181 | `starter:ps_played` | -0.808 | `-0.8078251417977649` |
| 182 | `starter:fouls6` | +0.357 | `+0.3566174346141799` |
| 183 | `starter:foul_trouble` | -0.912 | `-0.9122797198279982` |
| 184 | `starter:five_fouls` | +0.951 | `+0.9513698893578162` |
| 185 | `starter:gap_started` | +0.639 | `+0.6393361038062737` |
| 186 | `starter:gap_late_started` | -2.361 | `-2.3610170898109635` |
| 187 | `starter:gap_late_minutes` | +1.067 | `+1.067293604114155` |
| 188 | `starter:close_q4_started` | +0.126 | `+0.12571139488888108` |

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

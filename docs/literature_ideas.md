# Ideas from the literature: a log (from 25 December 2026)

Aaron John Danielson, Portal Pivot Machine Learning

A scan of the literature on choice among sets, ranking and forecast combination (25 December 2026) gave six leads. They are
tried here one at a time. Each form is chosen on 2023-24, fitted to 2018-19 to 2022-23, under a rule written down before
scoring; what is chosen is confirmed once on 2024-25. Kept is what predicts rotations better, here or in the rotation
model's simulated games.

| | idea | source | status |
|---|---|---|---|
| 1 | pairs who come in together (1b: separate weights for starters on the bench, `2026-12-26_starter_copy`, −0.014 on 2024-25) | set-choice models with pair terms | kept: `2026-12-25_together` (−0.033 on 2024-25; `docs/method.md`); in the rotation model, −0.005 against the score version at observed changes, level in complete games |
| 2 | blend chart versions (stacking) | Yao, Vehtari, Simpson and Gelman 2018 | not kept: no form beat the chart in service on 2023-24 |
| 3 | context effects for who starts | Seshadri, Peysakhovich and Ugander 2019; Tomlinson and Benson 2021 | not kept: at most −0.0007 on 2023-24, interval across zero |
| 4 | each player's clock (timing of changes) | the rotation model's backtest | not taken: the rotation model already has each player's minute profile |
| 5 | the whole five's roles (log-determinant) | Gartrell, Paquet and Koenigstein 2019 | not kept: −0.0021 on 2023-24, interval just across zero |
| 6 | standing that drifts; copying recent fives | Glickman 1993; Benson, Kumar and Tomkins 2018 | not kept: no gain on 2023-24 |
| 7 | a learned energy for who starts (a pair network beside the chart's inputs) | energy-based models; neural set functions | kept: N2, −0.0128 on 2023-24 and −0.0247 on 2024-25; stored as `2026-12-28_pair_net` (`net.py`), in service since 28 December 2026 |
| 8 | a neural every-change law, its player encoder shared with the chart's (multi-task) | multi-task learning; energy-based set choice | under way: rule written 29 December 2026 (below) |
| 9 | gradient-boosted trees as the pair energy: a check of whether the gain is the interactions or the network | functional gradient boosting of a conditional logit | planned, a check |
| 10 | several fits of `pair_net` from different seeds, averaged | deep ensembles (Lakshminarayanan, Pritzel and Blundell 2017) | planned |
| 11 | self-attention over the available players before the pair network | Set Transformer (Lee et al. 2019) | planned; needs automatic differentiation (PyTorch) |
| 12 | a sequence encoder over the team's recent games | transformers or GRUs over event sequences | planned; needs automatic differentiation |

## 1a. The pairs version with the score version's weights when one player comes in (26 December 2026)

**Why.** In the rotation model's in-game step, `2026-12-25_together` is worse than `2026-12-25_margin` at changes where one
player comes in (+0.0043 on 2024-25, its build notes 5.45). A single entrant has no pair term, so the loss is from the player
weights, refitted beside the pairs. A hybrid would use the score version's weights when one comes in and the pairs version's
when two or more do.

**Rule.** Kept if, on 2023-24 (both laws fitted to 2018-19 to 2022-23, as in their experiments), the hybrid's log loss less
the pairs version's has a 90% interval (games resampled) below zero. 2024-25 is not used to choose.

**Result.** It is not kept. When one comes in (30,462 changes), the pairs version is no worse than the score version on
2023-24: −0.0004 [−0.0010, +0.0002]. So the hybrid less the pairs version is +0.0003 [−0.0001, +0.0007] overall. When two
or more come in, the pairs gain is −0.0914 [−0.0978, −0.0848] and the hybrid keeps it.

| one comes in, by who left and who came | changes | pairs less score version |
|---|---|---|
| bench player for a bench player | 2,853 | −0.068 |
| bench player for a starter | 12,893 | +0.002 |
| starter for a starter | 4,937 | −0.003 |
| starter for a bench player | 9,779 | +0.018 |

The single-entrant weights trade a starter's return (worse) against bench-for-bench changes (better). Holding them at the
score version's would give up both. The rotation model's one-out loss on 2024-25 is also partly its own step's refitted
coefficients (its 5.45). A fix aimed at a starter's return would be a new form, to be chosen on 2023-24 like the others.

## 1b. Separate weights for a starter coming back (26 December 2026)

**Why.** Section 1a found that, with one player coming in, the pairs version is worse than the score version when a starter
comes back for a bench player (+0.018 on 2023-24) and better when a bench player replaces a bench player (−0.068). One set
of player weights serves both. Whether a bench player started the game is known before the change (`started` among his
inputs), so the 28 inputs can carry a second copy of their weights for players who started.

**Forms**, each the pairs version (P2 of `together_exp.py`, the form of `2026-12-25_together`) with a copy of the 28 player
inputs times `started`:

- B1: the starter copy, the same at every change
- B2: the starter copy at changes where only bench players left (where a starter comes back for a bench player)
- B3: both

The copies get the regime copies' ridge (1e-5).

**Rule, written down before fitting.** Fitted to 2018-19 to 2022-23 on the pairs experiment's events and scored on 2023-24.
Among B1 to B3 whose log loss less P2's has a 90% interval (games resampled, 2000) below zero, take the lowest, preferring the
simpler (B1 < B2 < B3) within 0.001 of it. Its first-exit difference from P2 must have a 90% upper bound of +0.002 or less.
Reported, not gated: by who came in (starter for a bench player, bench player for a bench player, and the rest) and by how
many came in. If one is chosen, it is fitted to 2018-19 to 2023-24 and confirmed once on 2024-25, against `2026-12-25_together`,
only when it is packaged.

**Result (26 December 2026).** Fitted to 2018-19 to 2022-23 (221,320 changes), scored on 2023-24 (46,052). A check with
no copies (B0) gave P2's loss on every change exactly (1.3078).

| form | log loss | less P2 | 90% interval | set right | first exits |
|---|---|---|---|---|---|
| P2 (the pairs version's form) | 1.3078 | | | 56.7% | |
| B1 | 1.2908 | −0.0169 | [−0.0185, −0.0154] | 57.3% | −0.0069 [−0.0084, −0.0054] |
| B2 | 1.3023 | −0.0054 | [−0.0063, −0.0046] | 56.9% | +0.0001 |
| B3 | 1.2901 | −0.0177 | [−0.0193, −0.0160] | 57.2% | −0.0084 |

All three pass. B3 is lowest, but B1 is within 0.001 of it and simpler, so **B1 is chosen**. B3 also stopped at the solver's
1,000 steps without converging. Its first exits improve, well inside the bound.

B1 less P2, by who came in (one player in / all changes):

| who came in | one in | all |
|---|---|---|
| starter for a bench player | −0.0079 [−0.0101, −0.0057] | −0.0093 |
| bench player for a bench player | −0.0287 [−0.0386, −0.0192] | −0.0404 |
| bench player for a starter | −0.0045 | −0.0101 |
| starter for a starter | −0.0415 | −0.0447 |
| mixed | | −0.0168 |

Every kind improves, including those 1a found worse. With one player in the gain is −0.0138; with two or more, −0.0230.
The bench-for-bench gain of the pairs is kept and grows. The largest starter copies: rest +3.81 (a starter comes back on his
rest clock far more than a bench player does), late score gap for a starter −2.28, minutes left in his budget −2.19, share
played −2.14, late minutes +1.68, five fouls +1.60, recent minutes +1.50, foul trouble −1.16.

**Packaged and confirmed (26 December 2026): `2026-12-26_starter_copy`, not in service.** `change.STARTER`, 28 weights after
the pairs' 20 (188 in all). Its 2023-24 score equals the experiment's (1.2908). On 2024-25, under a rule written down before the
fit, it scores 1.3151 against 1.3286 for `2026-12-25_together`: −0.0136 [−0.0151, −0.0120], first exits −0.0074 [−0.0088,
−0.0059]. The rotation model's reader needs the starter copy (its weights times `started`); a trial table adds a `starter` block.

## 2. Blend chart versions

**Why.** The chart in service leans on the team's last game. The settled-five charts of 22 December (`experiments/settled_five.py`)
lean on standing instead: worse alone (by 0.23 on 2023-24), but wrong in other places. Boozer, back from an absence, gets 0.06 to
start from the chart in service and 0.83 from S1 with everyone available. A blend may take the settled view where it is right.

**Members**, each fitted as in `experiments/settled_five.py`: M0, the form in service; S1, standing only, with the settled five
in place of the last game's; S2, S1 with recent play.

**Forms.** The blend's own weights are fitted on the season before the one scored, from members fitted to the seasons before
that, so no blend weight sees the season it is scored on or the seasons its members were fitted to.

- T: M0 tempered, P ∝ P_M0^α (a control: what a temperature alone gives)
- L1: a linear blend of M0 and S1, π P_M0 + (1 − π) P_S1
- L: a linear blend of M0, S1 and S2
- LC: L with separate weights for games where who can play changed (a starter of the last game missing, or a player back) and
  games where it did not
- G: a geometric blend, P ∝ P_M0^α0 P_S1^α1 P_S2^α2

**Rule, written down before scoring.** Among the forms whose 2023-24 log loss less M0's has a 90% interval (games resampled,
2000) below zero, take the lowest, preferring the simpler (T < L1 < L < LC < G) within 0.001 of it. It is kept if its
2024-25 difference from M0 (blend weights fitted on 2023-24, members fitted to 2018-19 to 2023-24) has a 90% interval below
zero. Reported, not gated: games where who can play changed and where it did not; the five right.

**What keeping it would change.** The rotation model reads the stored chances and recomputes them; a blend is a new formula, to
be agreed with it and declared with the hub before any build writes it.

**Result (26 December 2026).** Members fitted to 2018-19 to 2022-23, scored on 2023-24 (log loss per opening, 2,460 games):
M0 0.871, S1 1.100, S2 0.966. Blend weights fitted on 2022-23 (members fitted to 2018-19 to 2021-22).

| form | weights | 2023-24 less M0 | 90% interval | changed | unchanged | five right |
|---|---|---|---|---|---|---|
| T | α = 1.07 | −0.0024 | [−0.0051, 0.0004] | −0.0024 | −0.0025 | 76.8% |
| L1 | 0.89 M0, 0.11 S1 | +0.0038 | [0.0011, 0.0060] | +0.0034 | +0.0044 | 76.7% |
| L | 0.83, 0.06, 0.10 | +0.0032 | [0.0000, 0.0059] | +0.0020 | +0.0052 | 76.6% |
| LC | by changed or not | +0.0029 | [−0.0002, 0.0058] | +0.0041 | +0.0008 | 76.5% |
| G | α = 0.86, 0.12, 0.10 | +0.0036 | [−0.0013, 0.0084] | +0.0017 | +0.0070 | 76.5% |

No form's interval is below zero, so none is chosen and 2024-25 was not scored. Every blend that gives the settled charts
weight does worse than the chart in service, in games where who can play changed as well as where it did not: the settled
view is not right in enough places to pay for itself, at least not as a fixed share. The only gain is from tempering
(α slightly above 1, the chart a little too unsure), and it is small and not sure. Boozer-like cases, a starter back from an
absence, need an input the chart learns, not a second chart mixed in; ideas 3 and 6 aim there.

Cost: the members took 5.5 hours (nine chart fits, 3.7 GB); the blend, 7 minutes. Members in
`$DEPTH_CHART_SCRATCH/stacking_members.pkl`, results in `stacking.json`.

## 3. Context effects for who starts

**Why.** In the chart, a player's part of a five's score is his own record plus the vacancy inputs (who of the last game's five is
missing). Who else is available reaches him only through the fives he could be in. Context-dependent choice models let every
available player shift every other player's score: a third guard on the bench may change a guard's chance to start even when he
would not start himself. Here that is a few inputs, each a sum over the other available players weighted by how close their
listed positions are, $c_{ik} = e^{-0.7\,|\mathrm{pos}_i - \mathrm{pos}_k|}$ (the walk's step), so the shift is bilinear in the two players'
records, as in Tomlinson and Benson's linear context logit.

| input | for player $i$, over the other available players $k$ |
|---|---|
| near_starts | $\sum_k c_{ik}\, r_k$, $r$ the long start rate |
| near_starts_x_own | near_starts $\times\, r_i$ |
| near_minutes | $\sum_k c_{ik}\, m_k$, $m$ the long minutes over 48 |
| near_minutes_x_own | near_minutes $\times\, m_i$ |
| ahead_near | $\sum_k c_{ik}\,[r_k > r_i]$: how many at his position stand ahead of him |
| roster_minutes_x_own | $m_i \sum_k m_k$ |
| roster_starts_x_own | $r_i \sum_k r_k$ |

**Forms**, each the chart in service (M0) with inputs added as vacancy inputs: K1 the first two; K2 the first five; K3 all seven.

**Rule, written down before scoring.** Each form and M0 fitted to 2018-19 to 2022-23 and scored on 2023-24. Among the forms
whose log loss less M0's has a 90% interval (games resampled, 2000) below zero, take the lowest, preferring the simpler
(K1 < K2 < K3) within 0.001 of it. It is kept if, fitted to 2018-19 to 2023-24, its 2024-25 difference from M0 has a 90%
interval below zero. Reported, not gated: games where who can play changed and where it did not; the five right. M0's
per-game losses are those of idea 2's members, fitted the same way.

**What keeping it would change.** New vacancy inputs at the end of `VACANCY`: a new chart version, and the rotation model's
recomputation of the stored chances would need them.

**Result (26 December 2026).** Fitted to 2018-19 to 2022-23, scored on 2023-24 (2,460 games); M0 0.8712, five right 76.8%.

| form | log loss | less M0 | 90% interval | changed | unchanged | five right |
|---|---|---|---|---|---|---|
| K1 | 0.8710 | −0.0002 | [−0.0009, 0.0005] | −0.0002 | −0.0000 | 76.8% |
| K2 | 0.8704 | −0.0007 | [−0.0022, 0.0007] | −0.0016 | +0.0009 | 77.0% |
| K3 | 0.8705 | −0.0006 | [−0.0027, 0.0014] | −0.0013 | +0.0006 | 76.8% |

No form's interval is below zero, so none is chosen and 2024-25 was not scored. The chart already sees most of what the
other available players say: they compete inside the fives it scores, and the vacancy inputs say who of the last five is
missing. What is left is at most a thousandth, nearly all of it in games where who can play changed (K2 −0.0016 there). The
weights K2 learns read sensibly (a player with many minutes gains when the players near his position also play many; one
gains less where many near him start), but the gain is too small to pay for seven inputs the rotation model would have to
recompute. Each fit took 47 to 57 minutes, 2 GB.

## 4. Each player's clock

**Why.** In the rotation model's full games a starter's first exit comes late (8.6 minutes against 7.8 observed, its build
notes 5.43). If a player's own past says when he leaves and comes back, this spoke could hand that over beside the chart.

**How much his own past says** (`experiments/clock.py`; the hub's stints, regular season, walked in date order; 2023-24
scored, game minutes). Each forecast is the league's mean so far for his place among tonight's players (rank), his own
faded past pulled toward it by three games (own), or own plus his team's lean for that place (team).

| | n | observed mean | rank | own | team |
|---|---|---|---|---|---|
| starter's first exit, mean absolute error | 12,300 | 8.03 | 1.59 | 1.26 | 1.25 |
| starter's first return | 11,274 | 13.99 | 2.94 | 2.27 | 2.21 |
| first entry from the bench, first half | 11,097 | 8.28 | 1.91 | 1.73 | 1.72 |
| first starter to leave, picked right | 2,460 | | 40.5% | 60.6% | 61.2% |

A player's own past cuts the error by a fifth for starters and picks the first to leave half again as often; the team adds
little beyond its players.

**Not taken.** The rotation model already has this: since 26 October (`v1l`) every player carries his own rotation template,
the faded share of each regulation minute he spent on court, in its lineup score and its hazard. What its notes find wrong is
the shape of the timing, not the player: observed survival of the opening five collapses between 5:00 and 6:00 (the first
dead ball after the 7:00 mark) while its hazard falls smoothly, and the regularity of the five barely moves the timing (its
5.20). That belongs to its stoppage process. The numbers above are here if it wants a check on its templates.

## 5. The whole five's roles

**Why.** The chart scores a five's make-up by listed positions only: how many guards and bigs, two of one position, the
height against the last five. Two ball-handling guards, or two bigs who do not shoot, are not seen. A determinantal point
process scores a set by the volume its members' role vectors span: alike players shrink it. The question is whether that
adds to what the chart has, and whether the whole-five volume says more than its pairwise part.

**Roles.** From the hub's box scores, each player's faded rates a minute (fade 0.98 a game, pulled toward the league's rates
by 150 minutes) of field-goal tries, free-throw tries, offensive and defensive rebounds, assists, steals, blocks, turnovers
and fouls, before each game's date; standardized with the means and spreads of 2018-19 to 2022-23. Two players are alike by
$S_{ij} = \exp(-\lVert z_i - z_j \rVert^2 / 2d)$, $d = 9$.

| input | of a five $F$ |
|---|---|
| role_alike (pair) | $\sum_{i<j \in F} S_{ij}$ |
| role_volume (five) | $\log\det(S_F + 10^{-3} I)$ |

**Forms**, each the chart in service (M0) with: R1 role_alike; R2 role_volume; R3 both.

**Rule, written down before scoring.** As for idea 3: each form fitted to 2018-19 to 2022-23 and scored on 2023-24; among the
forms whose log loss less M0's has a 90% interval (games resampled, 2000) below zero, take the lowest, preferring the
simpler (R1 < R2 < R3) within 0.001 of it; kept if, fitted to 2018-19 to 2023-24, its 2024-25 difference from M0 has a 90%
interval below zero. Reported, not gated: changed and unchanged games; the five right; the weights' signs (negative for
role_alike and positive for role_volume would mean coaches spread roles).

**Result (26 December 2026).** Fitted to 2018-19 to 2022-23, scored on 2023-24 (2,460 games); M0 0.8712, five right 76.8%.
Every available player had a box-score line, so none was given the league's rates.

| form | weights | log loss | less M0 | 90% interval | changed | unchanged | five right |
|---|---|---|---|---|---|---|---|
| R1 | role_alike −0.32 | 0.8697 | −0.0015 | [−0.0043, 0.0014] | −0.0026 | +0.0005 | 76.8% |
| R2 | role_volume +0.25 | 0.8690 | −0.0021 | [−0.0043, 0.0002] | −0.0025 | −0.0016 | 76.7% |
| R3 | −0.29, +0.04 | 0.8695 | −0.0017 | [−0.0044, 0.0012] | −0.0027 | +0.0002 | 76.8% |

No form's interval is below zero, so none is chosen and 2024-25 was not scored. The signs are as expected, coaches spread
roles, and the whole five's volume does a little better than its pairwise part and alone (R3 gives the volume almost no
weight beside the pairs, so the two say much the same). The gain is two thousandths, nearly the size of what the guard and
big counts already take, and R2 is the closest of the ideas so far to passing. If a later change makes room for it, a
role volume built in the walk is the one to try again, perhaps with shooting from three, which the hub's box rows here lack.
Each fit took 38 to 44 minutes.

## 6. Standing that drifts; copying recent fives

**Why.** The chart's standing is a faded start rate over the games a player was available for (long and short), the same
however long he was away; and a five's own history is how many of this season's games it started (`times_started`), the
first as much as the last. Glickman's rating carries an uncertainty that grows with time away; repeat-consumption models
copy recent choices more than old ones.

**Inputs.** Walked in date order over the chart's own rows (its availability rule), a game seeing only earlier dates:

| input | what |
|---|---|
| recent_five (five) | $\sum_g 0.7^{a_g - 1}$ over this season's earlier games $g$ the five started, $a_g$ games ago |
| drift_mean (player) | his standing $\mu$: the logit of his chance to start when available |
| drift_sd (player) | its uncertainty $\sigma$ |

The standing is a Kalman filter on the logit: a new player starts at $\mu = -2$, $\sigma^2 = 2$; $\sigma^2$ grows by 0.003 a
day, by 0.5 between seasons and by 1 on a change of team; each game he is available for updates
$\sigma^2 \leftarrow 1/(1/\sigma^2 + p(1-p))$, $\mu \leftarrow \mu + \sigma^2 (y - p)$ with $p$ the logistic of $\mu$, $y$ whether he
started. The numbers are set here, not fitted.

**Forms**, each M0 with: H1 recent_five; H2 drift_mean and drift_sd; H3 all three.

**Rule, written down before scoring.** As for ideas 3 and 5, simpler meaning H1 < H2 < H3. Reported, not gated: changed and
unchanged games; the five right; the weights.

**Result (26 December 2026).** Fitted to 2018-19 to 2022-23, scored on 2023-24 (2,460 games); M0 0.8712, five right 76.8%.

| form | weights | log loss | less M0 | 90% interval | changed | unchanged | five right |
|---|---|---|---|---|---|---|---|
| H1 | recent_five +0.09 | 0.8713 | +0.0002 | [−0.0004, 0.0007] | +0.0002 | +0.0001 | 76.8% |
| H2 | drift_mean +0.05, drift_sd +0.10 | 0.8714 | +0.0002 | [−0.0004, 0.0009] | +0.0004 | −0.0001 | 76.7% |
| H3 | +0.09, +0.05, +0.10 | 0.8716 | +0.0004 | [−0.0005, 0.0013] | +0.0007 | −0.0000 | 76.8% |

None is chosen. The chart's faded start rates on two time scales, the last game's five and its season count already hold what
the filter and the recency count say; the fit gives the new inputs small weights and they do no better out of sample. Each
fit took 36 to 41 minutes.

## What the six ideas leave

Only the first, pairs who come in together, was kept; it changed the every-change law, the part with the most left to learn.
For who starts, five further ideas each moved the 2023-24 log loss by less than 0.0025, none surely: a blend of charts,
context from the other available players, the five's roles, a standing that drifts and copying recent fives. The chart's
inputs already say most of what such models add, and what is left in who starts is mainly what no input here knows (a
coach's plans, a late scratch, a matchup choice). The role volume (−0.0021) is the one worth another try, built into the
walk with shooting from three. A player's clock carries real signal but is already in the rotation model as its templates.

## 7. A learned energy for who starts (27 December 2026)

The chart is an energy-based model: $P(F \mid A) \propto \exp u(F)$ over every five $F$ of the available players $A$, with
$u$ linear in the chart's inputs. This idea keeps that energy and adds a small network $g(F)$ to it, to find interactions the
inputs do not spell out. $x_j$ is a player's starting-order, missing-starter and position inputs (42: the chart's 28 priority and 8 vacancy inputs,
his position step as five 0/1 entries and his scaled height; written 39 here at first, corrected 28 December), standardized on the
fit's seasons; $q_{ij}$ the chart's four pair inputs (`experiments/neural_energy.py`).

**Forms**, each M0 with:

- N1, player net: $g(F) = \sum_{j \in F} a^\top \tanh(W x_j + b)$, 16 hidden units;
- N2, N1 and a pair net: $+ \sum_{i<j \in F} c^\top \tanh\big(P\,[x_i + x_j,\ x_i \odot x_j,\ q_{ij}] + e\big)$, 8 hidden units;
- N3, N1 and a five net: $+\ d^\top \tanh\big(R \sum_{j \in F} \tanh(V x_j + f) + h\big)$, 8 and 8 hidden units.

Exact likelihood over every five, L-BFGS-B with the exact gradient, from M0's fit (the networks' output weights at zero, the
rest drawn with seed 0), at most 3,000 steps; the chart's ridge on the linear weights.

**Rule, written down before scoring.** Each form's network penalty is $\lambda \in \{10^{-2}, 10^{-3}\}$, the one with the lower
log loss on 2022-23 when fitted to 2018-19 to 2021-22. Fitted to 2018-19 to 2022-23 with it and scored on 2023-24 against M0,
a form passes if the 90% interval of its difference (games resampled) is below zero; the chosen form is the first of N1, N2,
N3 that passes and is within 0.001 of the best that passes. Only the chosen form is fitted to 2018-19 to 2023-24 and scored on
2024-25, and kept if its interval there is below zero too. Nothing goes in service from this log.

**Result (28 December 2026).** Every form took $\lambda = 10^{-2}$: at $10^{-3}$ each overfits 2022-23 (N1 0.9449, N2 1.0046,
N3 1.0003, against 0.9174 for M0; N1 at $10^{-2}$ 0.9072, N2 0.9063, N3 0.9086). Fitted to 2018-19 to 2022-23 and scored on
2023-24 (2,460 games); M0 0.8712, five right 76.8%:

| form | log loss | less M0 | 90% interval | changed | unchanged | five right | steps | time |
|---|---|---|---|---|---|---|---|---|
| N1 | 0.8652 | −0.0059 | [−0.0116, −0.0003] | −0.0087 | −0.0009 | 76.8% | 436 | 6 min |
| N2 | 0.8584 | −0.0128 | [−0.0252, −0.0012] | −0.0122 | −0.0139 | 77.3% | 1,611 | 42 min |
| N3 | 0.8680 | −0.0031 | [−0.0090, 0.0024] | −0.0047 | −0.0002 | 76.9% | 322 | 33 min |

N1 and N2 pass; N2 is best by more than 0.001, so N2 is chosen. Fitted to 2018-19 to 2023-24 and scored on 2024-25 (2,460
games), against M0 fitted to the same seasons (1.1016, five right 70.8%):

| form | log loss | less M0 | 90% interval | changed | unchanged | five right |
|---|---|---|---|---|---|---|
| N2 | 1.0768 | −0.0247 | [−0.0377, −0.0118] | −0.0237 [−0.0411, −0.0056] | −0.0269 [−0.0415, −0.0123] | 70.9% |

N2 is kept. It is the largest gain in who starts since the last game's five was added, and it holds where the available
players changed and where they did not. It comes from the chances more than from the top five: the five right moves by a
tenth of a point, the log loss by two to three hundredths, so the pair network makes the chart surer where it is right and
less sure where it is wrong. The player network alone (N1) gains in changed games only, and a network over the whole five
(N3) adds little; what the linear energy misses is mostly between two players. The 2024-25 fit stopped at 3,000 steps
without converging (178 minutes); a longer fit could do a little better or worse. Two fits on 2022-23 were run again with
Apple's BLAS on one thread after it crashed under five processes; the others used its threads.

To use it, the chart would store the network's weights beside its own, and the rotation model's reader, which recomputes
the stored starting chances, would need the network's formula. Whether to package it is the user's decision.

**Packaged (28 December 2026).** On the user's word, `scripts/fit.py --form pair_net` stored `2026-12-28_pair_net` (`nba_depth_chart/net.py`;
the network under `net` in `chart.json`). Its fit equals the confirmed one: the same objective, 0.9353699, and 1.0768 on 2024-25. It is
not in service. The rotation model's reader computes the networks, and it and the game engine (B0) are to score it on 2024-25 against
the release in service: player minutes and points, spread, totals and win/loss.

**Downstream and in service (28 December 2026).** With only its opening law refitted on the chart (`mem_hub1225_v1w_dnp_s0_pn`), the
rotation model forecast the opening five of the 1,038 games of 2024-25 from 1 February with log loss 1.1796 against 1.2106. Over 517
of those games, 40 draws each, its error in player minutes fell by 0.236 minutes (90% interval 0.025 to 0.449) and its whole-game CRPS
by 0.169 (0.021 to 0.316); it was better by sign on 16 of 17 measures, clearly on 6, and clearly worse on none. Through it, the game
engine (B0, 260 games) was level on spread (margin CRPS −0.061, se 0.076), total (−0.020, se 0.045), winners and minutes. Player points
are not scored by either. The user put the chart in service on 28 December 2026.

**What the fit did.** Fitted together, the network took over most of the linear weights' work: the penalty took the player network's
output weights to about 1e-8, the largest linear weight fell from 4.5 to 0.13, and the linear part of a player's score (`priority`)
varies a quarter as much within a team-game (sd 0.63 against 2.65). The pair network sees each player through $x_i + x_j$ (scaled) in four pairs
of every five, so it carries his own record as well as the pair's.

## 8. A neural every-change law, sharing the chart's encoder (29 December 2026)

The every-change law in service (`2026-12-26_starter_copy`) scores a bench player $j$ at a change linearly: $s_j = x_j^\top(w + \sum_r w_r + \text{started}_j\,u)$, with $x_j$
his 28 inputs of the law (before the game, the game so far, fouls, the score) and $r$ the change's regimes (first exit, start of a period, bench only, both). A set $I$
that comes in scores $\sum_{j \in I} s_j$ plus the terms of pairs who come in together. Idea 7 found that the chart gained from a pair network; this idea asks the same
of the every-change law, and whether the chart's encoder helps it (`experiments/neural_change.py`).

Notation. $\rho$ is the change's four regimes as 0/1. $\tilde x_j$ is $x_j$ standardized on the fit's bench players. $r_j$ is the chart's 42 player inputs (28
priority, 8 vacancy, the position step as five 0/1 entries, scaled height; `chart.net_inputs`), $\tilde r_j$ the same standardized on the fit's bench players.
$c^H_{ij}$ is the chart's pair history (4 entries; `replacement.pair_inputs`). $O$ is the set of players who left the court at the change. $h_{ij} =
\tanh\big(W^{(2)}[\hat r_i + \hat r_j;\ \hat r_i \odot \hat r_j;\ c^H_{ij}] + b^{(2)}\big)$ is the chart's own pair encoder (its 8 hidden units), with $\hat r$ scaled
as the chart scales it; its weights are frozen.

**Forms**, each the law in service with, added to $s_j$:

- S, the chart's encoder between $j$ and each leaver: $+\sum_{i \in O} h_{ij}^\top(g + \sum_r g_r)$, 40 linear weights and no network fitted;
- C1, a player network on the law's own inputs: $+\,a^\top\tanh(W[\tilde x_j;\ \rho] + b)$, 16 hidden units;
- C2, C1 with the chart's player inputs: $+\,a^\top\tanh(W[\tilde x_j;\ \rho;\ \tilde r_j] + b)$, 16 hidden units;
- C2S, C2 and S;
- C3, C2 and a network of its own between $j$ and each leaver: $+\sum_{i \in O} c^\top\tanh\big(P[\tilde r_i + \tilde r_j;\ \tilde r_i \odot \tilde r_j;\ c^H_{ij};\ \rho] + e\big)$, 8 hidden units.

Exact penalised likelihood over every set that could have come in, by L-BFGS-B as `change.fit`, the gradient from PyTorch (float64, on the CPU). Each fit starts
from the linear law fitted to the same seasons (C0, refitted here), the networks' output weights and $g$ at zero, their other weights drawn with seed 0
(normal, sd one over the square root of the fan-in), and stops at 1,500 steps. The linear weights keep the law's ridge; the networks' weights carry
$\tfrac{\lambda}{2}\lVert\theta\rVert^2$.

**Rule, written down before scoring.**

1. Checks first: the torch law with the stored weights of the law in service must give `change.score`'s loss on every change of 2024-25 to 1e-9, and C0
   fitted to 2018-19 to 2022-23 must give 2023-24 within 0.0005 of the stored reference (1.2908, `1b`'s B1).
2. $\lambda \in \{10^{-2}, 10^{-3}, 10^{-4}\}$ is chosen once, on C2: the one with the lower 2022-23 log loss when fitted to 2018-19 to 2021-22. Every network form
   uses it (one inner step instead of four, for time).
3. Each form is fitted to 2018-19 to 2022-23 and scored on 2023-24 against C0 fitted to the same seasons. A form passes if the 90% interval of its difference
   (games resampled, 2,000 times) is below zero. The chosen form is the first of S, C1, C2, C2S, C3 that passes and is within 0.001 of the best that passes.
4. Only the chosen form is fitted to 2018-19 to 2023-24 and scored once on 2024-25, against the law in service (1.3151), and kept if its interval there is below zero too.

Reported, not gated: by how many came in, who left, who came in and period. Nothing goes in service from this log: a kept form goes to the user, then to the
rotation model and the game engine, as idea 7 did.

**What is not tried here.** Fitting the chart and the law together, one encoder trained on both (multi-task in full), would change the chart in service; it
is worth trying only if S or C2S, which borrow the chart's encoder as it is, gain.

## Next (planned 28 December 2026)

On 28 December 2026 the user approved ideas 8 to 12 of the table, to be tried under the same rule as the others: the form chosen
on 2023-24 (fitted to 2018-19 to 2022-23) under a rule written before scoring, confirmed once on 2024-25, then scored by the
rotation model and the game engine before any promotion. The order: 8 (approved earlier as the second half of "both, chart
first"), then the check 9, then 10, 11 and 12.

Where the loss is (the chart in service, 2024-25): a starter of the last game missing 1.94, the five changed with everyone there
1.77, the five unchanged 0.15. What failed before points the way: linear context terms (idea 3), the player network alone and a
network over the whole five (idea 7) gained nothing measurable; the pair network did.

**Catalogued for after 8 to 12** (the user, 28 December 2026), each blocked for a stated reason:

- **Text from injury reports or news.** The hub has pregame lineups only from 19 December 2026 (`lineups_pregame`, live only),
  so there is no history to fit on. Revisit when a season of them has been collected.
- **Coach-specific terms.** The hub has no usable data on past coaches. Revisit if it gains a coach for every past team-game.
- **Per-player embeddings.** They would break the rule that no player has a weight of his own, and a new player would start
  cold. Revisit only as embeddings computed from a player's record (amortized), not free weights.

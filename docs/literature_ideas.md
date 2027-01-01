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
| 8 | a neural every-change law, its player encoder shared with the chart's (multi-task) | multi-task learning; energy-based set choice | kept: C3 (a player network and one between entrant and leavers), −0.197 on 2023-24 and −0.203 on 2024-25; stored as `2026-12-29_change_net` (−0.207 on 2024-25); in the rotation model −0.103 at observed changes, better on 11 of 17 in complete games; in service since 30 December 2026 |
| 9 | gradient-boosted trees as the pair energy: a check of whether the gain is the interactions or the network | functional gradient boosting of a conditional logit | done, a check: the gain is the interactions; trees in place of the networks (T1) −0.016 below N2 on 2023-24, −0.009 on 2024-25 with the interval reaching zero, so not kept |
| 9b | the pair trees fitted with the chart's energy (L: linear and trees; J: N2 and trees) | backfitting a conditional logit with boosted trees | not kept: T2 chosen on 2023-24 (−0.007 against N2), −0.0007 on 2024-25 with the interval across zero; fitting together (L, J) did not beat trees on M0 held fixed |
| 10 | several fits of `pair_net` from different seeds, averaged | deep ensembles (Lakshminarayanan, Pritzel and Blundell 2017) | kept on the log: EP chosen on 2023-24 (−0.015 against N2), −0.020 on 2024-25 (−0.027 to −0.013); stored as `2026-12-30_ensemble` (1.0568 on 2024-25, member 0 = `pair_net` exactly); not in service, the rotation model to measure it |
| 11 | self-attention over the available players before the pair network | Set Transformer (Lee et al. 2019) | not kept: neither form passed on 2023-24 against N2+ (pooling D −0.008, interval reaching +0.0004; attention A +0.016, overfit), so nothing was scored on 2024-25 |
| 12 | a sequence encoder over the team's recent games | transformers or GRUs over event sequences | kept: the window W passed on 2023-24 (−0.012 against N2+) and on 2024-25 (1.0631, −0.014, −0.023 to −0.005); the GRU did not move. Level with the ensemble (+0.006, −0.002 to +0.014) |
| 12b | five window fits averaged | ensembles of seeds (idea 10) on idea 12's form | kept on the log: WE passed on 2023-24 (0.8291, −0.015 against EP) and on 2024-25 (1.0450, −0.012 against EP, −0.017 to −0.006; −0.032 against N2); by its rule the form to package; stored 1 January 2027 as `2027-01-01_window_ensemble` (1.0440 on 2024-25), not in service, the rotation model to measure it |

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

**Checks (29 December 2026).** With the stored weights of the law in service, the torch law gave `change.score`'s loss on all 47,444 changes of 2024-25
to 3.6e-14, and its gradient agreed with central differences, as did each network form's. C0 fitted to 2018-19 to 2022-23 (817 steps) gave 1.29082
on 2023-24 against the reference's 1.29083.

**The penalty.** C2 fitted to 2018-19 to 2021-22 and scored on 2022-23 (46,502 changes; C0 1.2993): $\lambda = 10^{-2}$ 1.2437, $10^{-3}$ 1.1228,
$10^{-4}$ 1.1073. So $\lambda = 10^{-4}$; the two lower values stopped at 1,500 steps without converging.

**Result on 2023-24.** Fitted to 2018-19 to 2022-23 and scored on 2023-24 (46,052 changes); C0 1.2908, the set that came in the most likely 57.2%:

| form | log loss | less C0 | 90% interval | set right | first exits | bench only | period start | fit |
|---|---|---|---|---|---|---|---|---|
| S | 1.2837 | −0.0071 | [−0.0082, −0.0059] | 57.3% | −0.011 | −0.003 | −0.010 | converged, 456 steps |
| C1 | 1.1177 | −0.1731 | [−0.1788, −0.1674] | 62.1% | −0.055 | −0.143 | −0.287 | 1,500 steps |
| C2 | 1.1010 | −0.1898 | [−0.1959, −0.1838] | 62.6% | −0.090 | −0.159 | −0.306 | 1,500 steps |
| C2S | 1.1011 | −0.1897 | [−0.1959, −0.1836] | 62.5% | −0.091 | −0.161 | −0.307 | 1,500 steps |
| C3 | 1.0942 | −0.1966 | [−0.2031, −0.1903] | 62.8% | −0.098 | −0.167 | −0.314 | 1,500 steps |

Every form passes; C3 is best, and no simpler form is within 0.001 of it, so C3 is chosen. Nearly all of the gain is C1's: a player network on the law's
own 28 inputs and the regimes, all known at the change and all in the linear law already. A linear law cannot bend its inputs: how long a player has
rested, how much of his usual minutes he has left and how late it is in a lopsided game act on his chances together and not in a straight line. The gain
is largest where several come in at once (−0.44 for three or more), in the fourth quarter (−0.28) and when bench players replace bench players (−0.37),
and smallest at a starter's first exit (−0.05). The chart's player inputs add 0.017 (C2), the chart's own pair encoder little (S alone −0.007; C2S
nothing over C2), and a network of its own between the entrant and each leaver 0.007 more (C3). No network fit converged in 1,500 steps.

**Confirmed on 2024-25.** C3 fitted to 2018-19 to 2023-24 (267,372 changes; 1,500 steps, not converged, 24 minutes) and scored once on 2024-25 (47,444
changes), against the law in service (1.3151; C0 refitted here gives the same, 1.31508):

| | log loss | less the law in service | 90% interval | set right |
|---|---|---|---|---|
| C3 | 1.1117 | −0.2034 | [−0.2091, −0.1978] | 61.6% against 55.9% |

By who left: a starter's first exit −0.086, starters later −0.224, bench only −0.167, both −0.260, the start of a period −0.337. By who came in: bench for
bench −0.363, starter for starter −0.186, bench in for a starter −0.177, a starter in for bench −0.138, mixed −0.303. By period −0.088, −0.199, −0.209,
−0.285; by how many came in −0.157 (one), −0.244 (two), −0.425 (three or more). Every interval is below zero. C3 is kept: the largest gain in any law
of this spoke since the entry law.

To use it, the law would store the networks' weights and scaling beside its linear weights, and the build's tables, which today give each block's
linear score for a reader to sum, would have to carry the networks' inputs (a player's 28 inputs and his 42 chart inputs, the leavers, the chart's
pair history) or the network's score at each change; the rotation model's in-game step, whose nightly check pins `change.json`, would need the formula
and a refit. Whether to package it is the user's decision; the rotation model hears of it before anything reaches a build.

**Packaged (29 December 2026).** On the user's word, `scripts/fit_change.py --net` stored `2026-12-29_change_net` (`nba_depth_chart/change_net.py`; the networks under `net` in `change.json`, in numpy, without PyTorch). With the confirmed weights the package's chances equal the experiment's to 12 digits. Fitted afresh, it scores 1.0935 on 2023-24 (fitted to 2018-19 to 2022-23) and 1.1082 on 2024-25 (fitted to 2018-19 to 2023-24), 0.2069 below the law in service (90% interval 0.2015 to 0.2122); a starter's first exit −0.091. Builds with it add the entry law's inputs themselves to `history_replacements` (`x_fill` .. `x_guards`) and `history_own` (`x_minutes_long_48` .. `x_minutes_short_48`), which the networks read. It is not in service: the rotation model is writing its reader and will measure it on a trial build and a trial 2024-25 state, then both users decide.

**Downstream (30 December 2026).** The rotation model's reader matched the stored chances (3.2e-15 for the law alone, 4.5e-7 end to end on the
200 parity changes). On the trial build, fitted before 1 February 2025 and scored on the 17,131 observed changes after it, its next-five log loss
fell from 3.3947 to 3.2916 with this law, −0.1030 (90% interval −0.1091 to −0.0966), twice the −0.0504 of `starter_copy`; the next five exactly
right rose from 21.8% to 23.4% (22.9% with `starter_copy`); every group gained, a starter's first exit by −0.179. Over 517 complete games, 40 draws
each, against the release in service with the same seeds: clearly better on 11 of 17 measures (whole-game CRPS −0.20, quarter CRPS −0.26, player
minutes error −0.35, partner error −1.0, first exit −0.036), clearly worse on one (changes a game 17.49 against 17.41; 16.52 observed), level on 5.
The first exit, which `starter_copy` lost, now gains. Service needs the build in the hub with its tables, a past state with entries, and a new pinned
`change.json` in the rotation model's nightly check; the decision is the users'.

**In service (30 December 2026).** Both users put it in service: this spoke's nightly from 15:22 UTC, the first build under it `2026-12-29_6519d17e28e5` (newest in the hub from 15:27), and the rotation model's release `mem_hub1225_v1w_dnp_s0_pnet_netmix` from 15:27, the neural law on half of each night's draws and its best match on the other half, its nightly pinned to this `change.json` (sha 852c3b22…). The 2024-25 past state under it is `2024-25_4f526fdb8b34`.

**What is not tried here.** Fitting the chart and the law together, one encoder trained on both (multi-task in full), would change the chart in service; it
is worth trying only if S or C2S, which borrow the chart's encoder as it is, gain.

## 9. Boosted trees as the pair energy: a check (30 December 2026)

The pair network of idea 7 (N2) gained −0.0128 on 2023-24 and −0.0247 on 2024-25. Is that gain the interactions between two
players, which any flexible learner given the same inputs would find, or the network's form, a smooth function fitted together
with the linear weights? Gradient-boosted regression trees are the usual other learner (`experiments/boosted_pairs.py`).

**Forms.** With $z_{ij} = [x_i + x_j,\ x_i \odot x_j,\ q_{ij}]$, the 88 inputs N2's pair network sees, and $h$ a sum of
regression trees:

- T1: $u(F) = u_{M0}(F) + \sum_{i<j \in F} h(z_{ij})$, M0's linear energy held fixed: trees in place of the networks;
- T2: $u(F) = u_{N2}(F) + \sum_{i<j \in F} h(z_{ij})$, N2's energy held fixed: what is left between two players that the
  network misses.

**Fit.** Newton boosting of the exact likelihood over every five. For a pair the gradient of the loss is
$P(i, j \in F \mid A) - 1[i, j \text{ both started}]$ and the Hessian is taken as its diagonal $P(1 - P)$. Trees of depth 3,
step 0.1, leaf ridge 1, at least 5 of Hessian on each side of a split, each input cut into at most 32 bins at quantiles of the
fit's pairs. These are fixed; only the number of rounds is chosen.

**Rule, written down before scoring.**

- Rounds per form: fitted to 2018-19 to 2021-22, the count (at most 1,000) with the lowest 2022-23 log loss. T2's fixed
  energy there is N2 fitted again to 2018-19 to 2021-22 as in idea 7 ($\lambda = 10^{-2}$).
- Each form is fitted to 2018-19 to 2022-23 with its count and scored on 2023-24, against M0 and against N2 fitted to the same
  seasons (0.8584).
- How T1 reads: "the interactions" if its 90% interval against M0 is below zero and its gain is at least half N2's
  ($\le -0.0064$); "the network" if its interval reaches zero or its gain is under a quarter of N2's ($> -0.0032$);
  otherwise "both".
- A form whose 90% interval against N2 is below zero on 2023-24 is fitted to 2018-19 to 2023-24 with the same count and
  scored once on 2024-25 against N2 (1.0768, the chart in service); it is kept if its interval there is below zero too. If
  both forms pass, only the one further below N2 is scored. Otherwise nothing is scored on 2024-25. Nothing goes in service
  from this log.

**Checks before any score.** With no trees the loss equals the fixed energy's exactly; the pair gradient matches finite
differences (largest error 2e-8); one tree lowers the loss. A round takes about 2 seconds on the inner fit's 662,608 pairs.

**Result (30 December 2026).** The 2022-23 log loss was lowest after 133 rounds for T1 (0.8905 from M0's 0.9174) and 106 for T2
(0.9038 from N2's 0.9103); past that the trees fit the fit's seasons and lose on the next (T1 0.9321 at 1,000 rounds). T2's
N2, fitted again to 2018-19 to 2021-22, converged at 2,635 steps and scores 0.9103 on 2022-23, not idea 7's 0.9063 (that run
stopped at 3,000 steps after it crashed and was rerun on one thread); this touches only T2's count of rounds. Fitted to
2018-19 to 2022-23 and scored on 2023-24 (2,460 games; M0 0.8712, N2 0.8584):

| form | log loss | less M0 | 90% interval | less N2 | 90% interval | changed | unchanged | five right |
|---|---|---|---|---|---|---|---|---|
| T1 | 0.8428 | −0.0284 | [−0.0362, −0.0211] | −0.0156 | [−0.0263, −0.0046] | −0.0385 | −0.0104 | 77.2% |
| T2 | 0.8514 | −0.0197 | [−0.0332, −0.0069] | −0.0070 | [−0.0116, −0.0024] | −0.0238 | −0.0125 | 77.6% |

T1 reads "the interactions": trees given N2's pair inputs, with M0's energy held as it was, gain more than the network did.
Both forms pass against N2; T1 is further below, so only T1 is scored on 2024-25. Fitted to 2018-19 to 2023-24 (133 rounds)
and scored on 2024-25 (2,460 games), against M0 (1.1016) and N2, the chart in service (1.0768):

| form | log loss | less M0 | 90% interval | less N2 | 90% interval | changed | unchanged | five right |
|---|---|---|---|---|---|---|---|---|
| T1 | 1.0679 | −0.0337 | [−0.0428, −0.0247] | −0.0089 | [−0.0197, 0.0012] | −0.0409 | −0.0182 | 71.2% |

T1 is not kept: its interval against N2 reaches zero on 2024-25. The check's answer is plain all the same. The pair network's
gain is the interactions between two players, not the network: trees on the same inputs, with no player network and the
linear weights left at M0's, gain as much or more (−0.034 against M0 on 2024-25, N2 −0.025), in changed and unchanged games
alike. Trees also find something N2 misses (T2, −0.007 on 2023-24), which was not scored on 2024-25 under the rule. A
combined chart (N2's networks with trees, or trees refitted with the linear weights) would be a new form for a new rule,
not a reading of this one.

## 9b. Pair trees fitted with the chart's energy (30 December 2026)

Idea 9 left two leads. Trees on top of N2 held fixed (T2) gained on N2 where the available players changed (−0.0117 on
2023-24), but less than trees on M0's linear energy (T1), as if N2, fitted first, had taken part of the pair signal less well
than trees would. Here the trees and the energy are fitted together (`experiments/boosted_pairs.py`, `inner2` to `confirm2`).

**Forms.** In cycles: trees on the energy held fixed (Newton boosting as in idea 9, the same settings), then the energy refitted
with the trees held fixed (the exact likelihood, L-BFGS-B from where it stands, at most 500 steps; the chart's ridge on the
linear weights, $\lambda = 10^{-2}$ on the networks), at most three cycles; the trees add up across cycles.

- L: M0's linear energy and the trees (no networks), from M0;
- J: N2's networks and linear energy and the trees, from N2;
- T2 of idea 9 (N2 held fixed, one round of trees) is the third form, already fitted and scored on 2023-24.

**Rule, written down before the fits.**

- Schedule per form: fitted to 2018-19 to 2021-22 (J from N2 fitted to the same seasons, as T2's was). Each cycle boosts 300
  rounds and keeps the count with the lowest 2022-23 log loss; after each cycle's refit the 2022-23 log loss is kept, and the
  number of cycles is the one where it is lowest.
- Each form is fitted to 2018-19 to 2022-23 with its schedule and scored on 2023-24 against N2 fitted to the same seasons
  (0.8584). A form passes if its 90% interval against N2 is below zero; chosen is the first of T2, L, J that passes and is
  within 0.001 of the lowest log loss of those that pass.
- Only the chosen form is fitted to 2018-19 to 2023-24 and scored once on 2024-25 against N2, the chart in service (1.0768).
  That score is not clean: these forms were written after T1's score on 2024-25 had been seen, and 2025-26 may not be scored.
  So a form kept here (its interval against N2 below zero on 2024-25 too) is put to the rotation model, whose measurement on
  2024-25 from February decides with the users whether it is packaged; nothing goes in service from this log.

**Checks before any fit.** With no trees the refit's objective and gradient equal `neural_energy.objective`'s exactly; with
trees its gradient matches finite differences to 3e-9 (the weights on the chart's single-precision inputs, whose finite
differences are float32 noise in `neural_energy` too, left out).

**Result (30 December 2026).** The schedules, fitted to 2018-19 to 2021-22 and read on 2022-23: L kept 133, 209 and 21 rounds in
three cycles (2022-23 after each refit 0.9091, 0.8959, 0.8951); J kept 106, 29 and 9 (0.9007, 0.8999, 0.8991). Refitting the
energy after the trees lowered the fit's loss and raised 2022-23's for L (0.8905 after the first trees, 0.9091 after the
refit); for J it moved little either way. Fitted to 2018-19 to 2022-23 and scored on 2023-24 (2,460 games; M0 0.8712, N2 0.8584):

| form | log loss | less N2 | 90% interval | less M0 | changed | unchanged | five right |
|---|---|---|---|---|---|---|---|
| T2 | 0.8514 | −0.0070 | [−0.0116, −0.0024] | −0.0197 | −0.0238 | −0.0125 | 77.6% |
| L | 0.8548 | −0.0036 | [−0.0150, 0.0081] | −0.0164 | −0.0245 | −0.0018 | 76.9% |
| J | 0.8522 | −0.0061 | [−0.0121, −0.0005] | −0.0189 | −0.0251 | −0.0079 | 77.3% |

T2 and J pass; T2 has the lowest log loss and is the simplest, so T2 is chosen. Fitted to 2018-19 to 2023-24 (106 rounds on
N2 of the same seasons) and scored once on 2024-25 (not clean, as the rule says), against N2 (1.0768):

| form | log loss | less N2 | 90% interval | less M0 | changed | unchanged | five right |
|---|---|---|---|---|---|---|---|
| T2 | 1.0762 | −0.0007 | [−0.0057, 0.0044] | −0.0254 | −0.0246 | −0.0273 | 71.1% |

Nothing is kept. Fitting the trees and the energy together does not beat trees on M0 held fixed (T1, 0.8428 on 2023-24): the
refit fits the fit's seasons better and the next season worse, most for the linear energy (L). Trees on top of N2 (T2) gain
on 2023-24 but not on 2024-25. Of all the pair-tree forms, T1 is still the best on both seasons (−0.0156 and −0.0089 against
N2), but not surely on 2024-25. What the pair network leaves between two players is small, and no form here finds it surely.

## 10. Several fits of the pair network, averaged (30 December 2026)

The pair network (N2, `pair_net`) is fitted once, from networks drawn with seed 0, and its fit stops where L-BFGS-B stops; a
fit from another draw ends elsewhere. Averaging several such fits (deep ensembles; Lakshminarayanan, Pritzel and Blundell 2017)
removes some of that chance and often predicts better than any one of them (`experiments/seed_ensemble.py`).

**Forms.** Five members, each N2 fitted exactly as in idea 7 (from M0's fit, $\lambda = 10^{-2}$, at most 3,000 steps), its
networks drawn with seed $s \in \{0, \dots, 4\}$; seed 0 is idea 7's own fit (for 2024-25, the chart in service). With
$P_s$ and $u_s$ member $s$'s chances and energy:

- EP, the chances averaged: $P(F \mid A) = \frac15 \sum_s P_s(F \mid A)$;
- EU, the energies averaged: $P(F \mid A) \propto \exp \frac15 \sum_s u_s(F)$.

There is nothing to tune: the number of members and the penalty are fixed here, so there is no inner fit on 2022-23.

**Rule, written down before the fits.** Members 1 to 4 are fitted to 2018-19 to 2022-23. EP and EU are scored on 2023-24
against N2 (seed 0, 0.8584); a form passes if its 90% interval against N2 is below zero, and the chosen form is the first of
EP, EU that passes and is within 0.001 of the lowest log loss of those that pass. Only then are members 1 to 4 fitted to
2018-19 to 2023-24, and the chosen form scored once on 2024-25 against N2 (1.0768); it is kept if its interval there is below
zero too. Each member's own score is reported beside the ensemble's, to show how far a single fit depends on its seed.
Nothing goes in service from this log: a kept ensemble would store five networks in `chart.json`, and the rotation model's
reader, which recomputes the stored chances, would need to average them; it would measure it before anyone decides.

**Check before the fits.** With one member, both forms give that member's own log loss (to 2e-15) and its five.

**2023-24 (fitted to 2018-19 to 2022-23).** All members converged (1,538 to 2,456 steps). One fit depends on its seed by about
as much as N2 beat M0: member 3 is worse than seed 0 by 0.012, its interval above zero.

| | log loss | against N2 (90% interval) | five right |
|---|---|---|---|
| M0 | 0.8712 | | 0.768 |
| N2 (seed 0) | 0.8584 | | |
| seed 1 | 0.8550 | −0.0034 (−0.0126, 0.0058) | |
| seed 2 | 0.8569 | −0.0015 (−0.0116, 0.0079) | |
| seed 3 | 0.8707 | +0.0123 (0.0016, 0.0224) | |
| seed 4 | 0.8560 | −0.0024 (−0.0132, 0.0078) | |
| EP | 0.8437 | −0.0146 (−0.0218, −0.0078) | 0.780 |
| EU | 0.8438 | −0.0146 (−0.0212, −0.0081) | 0.779 |

Both pass; EP has the lower log loss, so EP is chosen. Against M0, EP gains on openings where the five changed (−0.032) and where
it did not (−0.019).

**2024-25 (fitted to 2018-19 to 2023-24), scored once.** Members 0 and 3 stopped at the 3,000-step limit, the others converged
(1,211 to 1,939 steps).

| | log loss | against N2 (90% interval) |
|---|---|---|
| M0 | 1.1016 | |
| N2 (seed 0, in service) | 1.0768 | |
| seed 1 | 1.0720 | −0.0048 (−0.0144, 0.0048) |
| seed 2 | 1.0647 | −0.0121 (−0.0221, −0.0026) |
| seed 3 | 1.0792 | +0.0024 (−0.0073, 0.0120) |
| seed 4 | 1.0700 | −0.0068 (−0.0168, 0.0032) |
| EP | **1.0568** | **−0.0200 (−0.0267, −0.0133)** |

EP against M0: −0.0448 (−0.0564, −0.0334); five changed −0.054, unchanged −0.026; five right 0.716 against 0.708.

**Conclusion.** Kept on the log: the ensemble beats the chart in service on 2024-25 by 0.020, close to the 0.025 by which N2
beat M0 (1.1016 to 1.0768), and more than twice the trees' gain (idea 9, −0.009). The gain comes from averaging, not from a
lucky seed: no single member's interval is clearly below zero in both seasons. Nothing changes in service. To use it, `chart.json`
would carry five networks, the chart would average the five members' chances, and the rotation model's reader, which recomputes
the stored chances, would have to do the same; it would then measure the ensemble before the users decide.

**Packaged (30 December 2026).** The user approved packaging the ensemble. `chart.Chart.members` holds the five members, `net.fit` takes the seed and
`scripts/fit.py --form ensemble` fits them. `2026-12-30_ensemble` reproduces the experiment: 1.0568 on 2024-25 and 71.6% five right. Its member 0 is
`2026-12-28_pair_net` to the last digit, and the members' steps are the experiment's. The rotation model will compute log P_EP(z | A) from the members'
weights as one term of its opening law, and will measure the chart on a scratch build before anyone decides.

**In the rotation model's opening law (30 December 2026).** Its law (release v1y) was fitted with the chart term log P_EP on the 1,422 openings of
2024-25 before 1 February and scored on the 1,038 after. The pair was the same-data build of `pair_net`.

- Log loss: 1.1586 against 1.1796, −0.0210 (−0.0305 to −0.0119). Five right: 69.5% against 68.8%, +0.007 (−0.003 to +0.016).
- By group: changes by the coach's choice 1.743 against 1.765; forced changes 1.858 against 1.894; unchanged fives 0.136 against 0.143.
- Its reader reproduced the stored chances on all 2,460 team-games (2.3e-15).

The gain is about as large as in this spoke's own score. Its complete-game backtest waits for its user.

## 11. Who else is available, read by attention (rule written 30 December 2026)

**Why.** In N2 a player's inputs $x_j$ are his own: who else is available tonight reaches them only through the vacancy inputs
(which of the last game's starters are missing, and who stood behind them) and through the fives he could be in. A coach chooses
among the players he has, so a guard's chance may depend on the other guards and bigs available even when neither of them would
start. Linear context terms for this gained nothing (idea 3, at most −0.0007), but the pair network showed that the gains are in
interactions (ideas 7 and 9). Here the pair network also sees a summary of the other available players, learned from their inputs
(`experiments/set_attention.py`).

**Forms.** For player $j$ in tonight's available set $A$, a context $c_j \in \mathbb{R}^8$ is made from the other available players'
scaled inputs $\tilde x_i$, $i \in A \setminus \{j\}$:

- D, pooling (Deep Sets; Zaheer et al. 2017): $c_j = \frac{1}{|A| - 1} \sum_{i \ne j} \tanh(V \tilde x_i + f)$;
- A, attention (one block, one head, as in the Set Transformer; Lee et al. 2019): with $q_j = Q \tilde x_j$, $k_i = K \tilde x_i$ and
  $v_i = V \tilde x_i$ of 8 entries each, $c_j = \sum_{i \ne j} \alpha_{ji} v_i$, where $\alpha_{ji} = \exp(q_j^\top k_i / \sqrt 8) / \sum_{l \ne j} \exp(q_j^\top k_l / \sqrt 8)$.

In both, the pair network's input grows from $[\tilde x_i + \tilde x_j,\ \tilde x_i \odot \tilde x_j,\ q_{ij}]$ (88 entries) by
$[c_i + c_j,\ c_i \odot c_j]$ (16 more): the context of a five comes in through its pairs, as everything else of N2's does. $c_j$
depends on $A$ and not on the five, so it is computed once for each opening, and the sum over every five stays exact. Nothing has
a weight of its own for any player or team.

**Fit.** Each form starts at N2's own fit to the same seasons (seed 0: `choose_N2` to 2022-23, `confirm_N2` to 2023-24). The
weights from the 16 new inputs into the pair network start at zero, so the start is N2 exactly. $Q$, $K$ and $V$ are drawn with
seed 0 (normal, standard deviation $1/\sqrt{42}$), and $f$ starts at zero. All the weights are then fitted together, with
L-BFGS-B, at most 3,000 steps, the chart's ridge on the linear weights and $\lambda = 10^{-2}$ on every network weight (N2's
penalty, not chosen again), so there is no inner fit. The gradient comes from PyTorch in double precision, checked against
finite differences.

**A control, N2+.** The 2024-25 N2 stopped at its 3,000-step limit without converging, so a form fitted onward from it could gain
from N2's own extra steps rather than from the context. N2+ is N2 fitted onward from its own fit, under the same limit, with no
context. Each form is compared with N2+ at the same cut. On 2023-24 N2 had converged (1,611 steps), so N2+ should stay at N2's 0.8584.

**Rule, written down before the fits.**

1. Fit D, A and N2+ to 2018-19 to 2022-23 and score them on 2023-24.
2. A form passes if the 90% interval of its difference from N2+ is below zero.
3. The chosen form is the first of D, A (the simpler first) that passes and is within 0.001 of the lowest log loss of those that pass.
4. Only then fit the chosen form and N2+ to 2018-19 to 2023-24, and score them once on 2024-25. The chosen form is kept if its
   interval against N2+ is below zero there too.

Each score is also reported against N2 itself (0.8584 and 1.0768), with the openings split as in idea 10 (a starter of the last
game missing; all five there, the five changed or not). The intervals resample games, not seeds. Idea 10 showed that a single fit
can move by about 0.01 with its seed, so a gain near the threshold would be read with that in mind.

**Against the ensemble.** The comparison is single fit against single fit. If a form is kept, whether an ensemble of it beats
the five-seed ensemble (idea 10) would need a rule of its own. 2024-25 would then have been seen twice, so that comparison would be
read as weaker evidence.

**Checks before the fits.**

1. With the new weights at zero, each form's loss on 2023-24 equals N2's to $10^{-10}$.
2. The gradient agrees with finite differences.
3. Reordering the available players reorders the contexts and changes no chance.
4. A player who is not available changes nothing.

**The checks, run 30 December 2026 before any fit** (`experiments/set_attention.py check`):

1. With the new weights at zero, D and A give N2+'s loss on every opening of 2023-24 exactly (largest difference 0). N2+ at
   its start matches idea 7's N2 to 9.5e-7 on an opening, and both means are 0.858374. The difference is the single precision of
   the five's inputs, which this code sums in another order. The 1e-10 of the rule holds between the forms and N2+, which is the
   comparison the rule makes.
2. On 60 openings with random weights, the largest relative gradient error is 1.8e-9 (D), 1.9e-9 (A) and 2.4e-9 (N2+). Forty
   weights were checked for D and A (twenty of them new) and twenty for N2+; the five's weights were left out, being in single
   precision as in idea 7.
3. Reordering the players reorders the contexts (to 3e-15) and leaves every pair's term in place (to 2e-15).
4. Four unavailable players added beside an opening's players change no context (to 9e-16).

**Cost.** Each fit should take about as long as N2's (25 to 50 minutes). At most two fits run at once, and none start until the
ensemble chart's fit (`2026-12-30_ensemble`) has finished. Nothing goes in service from this log.

**Result (30 December 2026).** Fitted to 2018-19 to 2022-23 and scored on 2023-24 (2,460 games). D and A ran for about three
hours each, not the 25 to 50 minutes expected, and both stopped at the 3,000-step limit. N2+ stopped after 2 steps: N2 had
converged, and N2+ scores N2's 0.8584 exactly.

| form | fit loss (per opening) | 2023-24 log loss | against N2+ (90% interval) | changed | unchanged | five right |
|---|---|---|---|---|---|---|
| N2+ | 0.9544 | 0.8584 | | −0.0122 | −0.0139 | 77.3% |
| D, pooling | 0.9508 | 0.8503 | −0.0081 (−0.0163, +0.0004) | −0.0220 | −0.0188 | 77.4% |
| A, attention | 0.9305 | 0.8739 | +0.0155 (+0.0030, +0.0282) | +0.0139 | −0.0170 | 77.6% |

The changed and unchanged columns are against M0, as in idea 7. Neither form passes. D's interval reaches +0.0004, and A is worse than N2+.

Nothing goes on to 2024-25, and nothing is kept.

**What it says.**

- **Attention overfits.** A lowers the loss on the fitted seasons the most (0.9305 against 0.9544), but is worse on the next season, most of all
  where the five changed (+0.014 against M0). With one head and the network's penalty, it learns which teammates matter in the fitted seasons, and
  that does not carry over.
- **Pooling may help a little.** D gains 0.008, about the size of the seed noise idea 10 measured, and its interval reaches zero. Its gain is spread
  over both kinds of opening rather than where a starter is missing.
- **Why no more is tried here.** Who else is available may still matter, but a stronger penalty or a cut in the context would be a new form, and
  2023-24 has now been seen for this idea. Here, as in idea 3, the other available players add little beyond what the vacancy inputs and the pairs
  carry.

## 12. A player's recent games, read in order (rule written 30 December 2026)

**Why.** The chart reads a player's past through summaries: clocks that fade with time (the long and short start rates and minutes), the team's last game
(who started it, who was promoted or pulled at the half, his minutes, his run of starts) and the season's counts of fives. The order of the games
inside those summaries is lost. Starting 3 of the last 3 is not the same as starting 3 of the last 10 at the start of that run, and the clocks blur
it. Here a small encoder reads each available player's last games for his team in order, and the pair network sees what it finds
(`experiments/sequence_encoder.py`).

**Inputs.** For player $j$ available in an opening of team $T$ on date $d$, and each of $T$'s last $L = 10$ games of the season before $d$,
oldest first, $s_{j,k}$ holds five entries, read from the hub's box scores and inactive lists (`hub.roster_rows`) with the chart's availability rule
(`games.rosters`, `dnp_reason_out`):

1. on the list, 0 or 1;
2. counted out, 0 or 1;
3. started, 0 or 1;
4. minutes over 48;
5. the days from that game to $d$, as $\log(1 + \text{days}) / \log 31$.

A game of $T$ before the season's tenth is missing, and is masked. A player new to $T$ has zeros for the games before he joined.
Only games before $d$ count, never one on $d$ itself, so no result reaches its own opening or another game of the same date.

**Forms.** Each gives $e_j \in \mathbb{R}^8$:

- W, a window: $e_j = \tanh(U\,[s_{j,1}; \dots; s_{j,L}] + f)$, all ten games at once, a missing game as zeros with a sixth entry set to mark it missing;
- G, in order: a GRU (Cho et al. 2014) with 8 hidden units run over $s_{j,1}, \dots, s_{j,L}$, its last state $e_j$; missing games are skipped.

As in idea 11, the pair network's input gains $[e_i + e_j,\ e_i \odot e_j]$, and its weights from these 16 inputs ($P_e$) start at zero, so each form
starts at N2 exactly. $e_j$ depends on the player and the date, not on the five, so it is computed once for each opening and the sum over every
five stays exact. No player or team has a weight of its own.

**The penalty on the new weights.** Idea 11's attention fitted its seasons best and was worse on the next one. So the penalty on the new weights
(the encoder and $P_e$), $\lambda_e \in \{10^{-2}, 10^{-1}\}$, is chosen for each form before anything is scored on 2023-24. Each form is fitted to
2018-19 to 2021-22 from N2's fit to those seasons (idea 9's, `n2_2022`, converged at 2,635 steps) and scored on 2022-23; it takes the
$\lambda_e$ with the lower log loss. N2's own weights keep $\lambda = 10^{-2}$, and the linear ones the chart's ridge. Otherwise the fit is idea 11's:
L-BFGS-B, at most 3,000 steps, from N2's fit to the same seasons, with the encoder's weights drawn with seed 0 (normal, standard deviation one over
the square root of the inputs) and $f$ and the GRU's biases at zero. The gradient comes from PyTorch in double precision.

**Rule, written down before the fits.**

1. **Inner.** W and G with each $\lambda_e$, fitted to 2018-19 to 2021-22 and scored on 2022-23: each form's $\lambda_e$.
2. **Choice.** W, G and the control N2+ (idea 11's: N2 fitted onward with no new inputs), fitted to 2018-19 to 2022-23 and scored on 2023-24.
   A form passes if its 90% interval against N2+ (games resampled) is below zero. The chosen form is the first of W, G (the simpler first) that
   passes and is within 0.001 of the lowest log loss of those that pass.
3. **Confirmation.** Only then are the chosen form and N2+ fitted to 2018-19 to 2023-24 and scored once on 2024-25. The form is kept if its
   interval against N2+ is below zero there too.

Each score is also reported against N2 itself (0.8584 and 1.0768), with the openings split by whether the five changed and whether a starter of
the last game was missing. Idea 10's seed noise (about 0.01 for one fit) is a reason to read a gain near the threshold with care. If a form is kept,
whether it adds to the five-seed ensemble (idea 10) would need a rule of its own, and 2024-25 would have been seen again.

**Checks before the fits.**

1. With $P_e$ at zero, each form's loss equals N2+'s exactly.
2. The gradient agrees with finite differences.
3. A game on the opening's own date, or after it, never enters a sequence: on a sample of openings, the sequences are rebuilt from the box scores
   with every game on or after $d$ removed from the hub's tables, and they are unchanged.
4. Missing games carry nothing: changing their entries changes no $e_j$ in G, and in W they are zeros with the sixth entry set.

**The checks, run 30 December 2026 before any fit** (`experiments/sequence_encoder.py seqs`, then `check`). The players' ids come from a
walk of today's hub tables. All 16,577 openings of idea 7's walk came back with the same inputs, and 7.3% of the game slots are missing (early season).

1. With $P_e$ at zero, W and G give N2+'s loss on every opening of 2023-24 exactly (largest difference 0). N2+ matches idea 7's N2 to 9.5e-7, as in
   idea 11.
2. On 60 mid-season openings of 2019-20 with random weights, the largest relative gradient error is 3.2e-9 (W), 1.3e-9 (G) and 3.5e-9 (N2+). Forty
   weights were checked for W and G (twenty of them new) and twenty for N2+. A first run on the season's first 60 openings also passed (3.0e-9,
   1.7e-9, 3.2e-9), but 94% of their games were missing, so it hardly tested the encoders.
3. On 40 random openings, the sequences rebuilt from the hub's tables with every game on or after the opening's date removed are the same (largest
   difference 0).
4. In W, a missing game's entries are all zero (on the early openings, where 94% are missing). In G, marking the first four games missing and
   changing their entries changes no $e_j$ (0).

**Cost.** About 3 hours a fit, as in idea 11, two at a time: the inner fits (four) about 6 hours, the choice (three) about 3, the confirmation
(two) about 3. Nothing goes in service from this log.

**Inner and choice, run 31 December 2026.** The fits were faster than planned: 7 to 54 minutes each, all converged.

1. Inner (fitted to 2018-19 to 2021-22, scored on 2022-23; N2 0.9103): W 0.9050 at $\lambda_e = 10^{-2}$ and 0.9104 at $10^{-1}$; G 0.9093 and
   0.9077. So W takes $10^{-2}$, G $10^{-1}$.
2. Choice (fitted to 2018-19 to 2022-23, scored on 2023-24, 2,460 openings, intervals over games):

| form | log loss | five right | against N2+ (90% interval) | steps |
|---|---|---|---|---|
| N2+ | 0.8584 | 0.7732 | | 2 |
| W, window | **0.8460** | 0.7764 | −0.0124 (−0.0174, −0.0075) | 1,372 |
| G, GRU | 0.8584 | 0.7732 | 0.0000 (−0.0005, +0.0005) | 343 |

Against M0 (0.8712), W is −0.0252 (−0.0381, −0.0123): −0.0283 (−0.0472, −0.0090) where the five changed (1,575 openings) and −0.0196 (−0.0333, −0.0047) where it
did not (885). N2+ against M0 is −0.0128 overall, −0.0122 and −0.0139 in those groups. So the window's gain over N2+ is in both groups, somewhat more where the five changed.
G barely left its start under $\lambda_e = 10^{-1}$. Only W passes, and the rule sends W to the confirmation.

The scores against M0 read idea 6's file of M0's scores for each opening (`stacking_members.pkl`), which a scratch cleanup emptied on
31 December. It was rebuilt with idea 6's own code for M0 alone. Today's walk gives the same openings, and the rebuilt M0 gives N2+ the same
difference from M0, intervals included, as idea 11 recorded (−0.0128, −0.0252 to −0.0012). The rule itself compares only against N2+.

**Confirmation, run 31 December 2026** (W and N2+ fitted to 2018-19 to 2023-24 from N2's fit, scored once on 2024-25, 2,460 openings).
W converged in 2,446 steps, N2+ in 439.

| form | log loss | five right | against N2+ (90% interval) |
|---|---|---|---|
| N2+ | 1.0770 | 0.7085 | |
| W, window | **1.0631** | **0.7195** | −0.0139 (−0.0226, −0.0053) |

**W is kept.** Against N2 (1.0768) it is −0.0137 (−0.0224, −0.0053). Against M0 (1.1016) it is −0.0385: −0.0446 (−0.0625, −0.0256)
where the five changed (1,678 openings) and −0.0252 (−0.0419, −0.0079) where it did not (782). N2+ against M0 is −0.0237 and −0.0264 in those
groups, so on 2024-25 the window's gain is where the five changed.

Against the five-seed ensemble (idea 10, 1.0568 on the same openings), W is +0.0063 (−0.0019, +0.0143). It gets more fives right (0.7195 against
0.7159), but neither is surely better on log loss. Whether W averaged over seeds beats the ensemble needs a rule of its own, and 2024-25 has
now been seen twice.

## 12b. Five window fits, averaged (rule written 31 December 2026)

**Why.** The window W (idea 12) and the average of five N2 fits (idea 10, EP) gained in different ways: W reads a player's last ten games, the
average smooths out the noise of one fit. On 2024-25 each is clear of N2, and W against EP is +0.0063 (−0.0019, +0.0143), level. If the gains add up,
an average of five W fits (WE) beats both, and it would be the form to package.

**Form.** $P_{\text{WE}}(S \mid A) = \frac{1}{5} \sum_{s=0}^{4} P_{W,s}(S \mid A)$, the average of chances as in EP. Member $s$ is W fitted from
idea 10's member $s$ (N2 fitted with seed $s$ to the same seasons), its window weights $U$ drawn with seed $s$ and $P_e$, $f$ at zero, so it starts at
that N2 member exactly. Member 0 is idea 12's W fit. Everything else is idea 12's W: $\lambda_e = 10^{-2}$ (W's inner choice, not chosen again),
N2's network weights at $\lambda = 10^{-2}$, the linear ones at the chart's ridge, L-BFGS-B up to 3,000 steps. Eight new fits: seeds 1 to 4,
fitted to 2018-19 to 2022-23 and to 2018-19 to 2023-24 (`experiments/sequence_ensemble.py`). A fit does not score the next season; scores come only
from the steps below.

**Rule, written down before the fits.**

1. **Choice.** WE fitted to 2018-19 to 2022-23 and scored on 2023-24 against EP fitted to the same seasons (0.8437). WE passes if its 90% interval
   against EP (games resampled) is below zero.
2. **Confirmation.** Only if it passes: WE fitted to 2018-19 to 2023-24, scored once on 2024-25 against EP (1.0568). WE is kept if the interval
   is below zero there too. To save time the members' fits to 2023-24 run before the choice, but nothing is scored on 2024-25 unless WE passes.
3. **What gets packaged.** If WE is kept, WE. If it fails either step, the user chooses between W alone and EP, which are level on 2024-25.

Each score is also reported against W alone and against N2, with the openings split by whether the five changed. 2024-25 will then have been seen
a third time (ideas 10, 12 and here), so the confirmation is weaker evidence than a first look; 2025-26 stays unscored.

**Checks before the fits.**

1. WE built from member 0 alone gives idea 12's W loss on every opening of 2023-24 exactly.
2. Each new member, before its fit, gives its N2 member's loss on 2023-24 (to the 9.5e-7 of idea 11's float32 sums).
3. EP recomputed here gives idea 10's 2023-24 log loss (0.8437).

**Cost.** Idea 12's W fits took 32 minutes (to 2022-23) and 69 minutes (to 2023-24) alone, so about 4 to 5 hours two at a time.

**The checks, run 31 December 2026 before any fit** (`experiments/sequence_ensemble.py check`).

1. WE from member 0 alone gives idea 12's W on every opening of 2023-24 exactly (largest difference 0, the same fives right).
2. Members 1 to 4 at their start give their N2 members' losses to 7.0e-7, 8.3e-7, 7.7e-7 and 1.0e-6. The last is a little above the 9.5e-7
   written in the rule; it is the same float32 summation in the kernel inputs, of the same size.
3. EP recomputed gives 0.8437, as idea 10 recorded.

**The first run was lost.** The fits started at 16:20 on 31 December. The machine restarted at 17:53 and emptied the scratch folder, which held
every fitted member of ideas 7, 10 and 12 as well. Nothing had been scored. Everything is fitted again from nothing in a folder that survives a
restart (`DEPTH_CHART_SCRATCH=~/.cache/nba_depth_chart/experiments`): the walk, M0, the five N2 members and the five W members for each cut, with
the same code, seeds and settings. Idea 12's penalty choice ($\lambda_e = 10^{-2}$ for W) is taken from this log, not fitted again. The fits to
2023-24 now start only if WE passes on 2023-24. The refits must reproduce what the log records before WE is scored: N2 0.8584, W 0.8460 and EP 0.8437
on 2023-24.

**The refits and the checks, finished 1 January 2027.** The fits ran two at a time from 18:12 on 31 December to 06:10 on 1 January (an N2 member
18 to 81 minutes, a W member 48 to 123). The refits give what the log records on 2023-24: N2 0.8584, W 0.8460, EP 0.8437, M0 0.8712. The three
checks were run again on the refitted members before the rule: member 0 alone gives idea 12's W exactly (largest difference 0); members 1 to 4
start within 7.0e-7, 8.3e-7, 7.7e-7 and 1.0e-6 of their N2 members; EP recomputed is 0.8437.

**Choice, run 1 January 2027** (fitted to 2018-19 to 2022-23, scored on 2023-24, 2,460 openings, intervals over games).

| form | log loss | five right | WE less this form (90% interval) |
|---|---|---|---|
| M0 | 0.8712 | 0.7683 | −0.0421 (−0.0538, −0.0311) |
| N2 | 0.8584 | | −0.0293 (−0.0373, −0.0216) |
| W, one window fit | 0.8460 | 0.7764 | −0.0169 (−0.0234, −0.0106) |
| EP, five N2 fits | 0.8437 | **0.7797** | −0.0146 (−0.0200, −0.0095) |
| WE, five window fits | **0.8291** | 0.7785 | |

Against EP, WE is −0.0196 (−0.0271, −0.0118) where the five changed (1,575 openings) and −0.0059 (−0.0109, −0.0008) where it did not (885).
**WE passes**, so the members were fitted to 2023-24 and the confirmation run.

**Confirmation, run 1 January 2027** (fitted to 2018-19 to 2023-24, scored once on 2024-25, 2,460 openings). The refits give what the log
records there too: M0 1.1016, N2 1.0768, W 1.0631, EP 1.0568.

| form | log loss | five right | WE less this form (90% interval) |
|---|---|---|---|
| M0 | 1.1016 | 0.7081 | −0.0566 (−0.0694, −0.0439) |
| N2 | 1.0768 | | −0.0318 (−0.0401, −0.0233) |
| W, one window fit | 1.0631 | 0.7195 | −0.0181 (−0.0242, −0.0122) |
| EP, five N2 fits | 1.0568 | 0.7159 | −0.0118 (−0.0172, −0.0063) |
| WE, five window fits | **1.0450** | **0.7207** | |

**WE is kept.** The two gains add up almost in full: the window is worth −0.014 on one fit and −0.012 on the average of five, and averaging
is worth −0.020 without the window and −0.018 with it. Against EP the gain is where the five changed, −0.0168 (−0.0242, −0.0095) in 1,678
openings; where it did not, −0.0011 (−0.0079, +0.0051) in 782. Against M0, WE is −0.0703 (−0.0860, −0.0524) where the five changed and −0.0271
(−0.0422, −0.0119) where it did not. By the rule, WE is the form to package.

What to hold against it:

- **Fits that stopped early.** Of the five window fits to 2022-23, member 0 converged (1,372 steps) and member 3 did (2,376); member 1 stopped
  at 2,785 steps with the optimiser's line search failing ("ABNORMAL"), and members 2 and 4 reached the limit of 3,000 steps. Of the fits to
  2023-24, members 0, 1, 2 and 4 converged (2,446, 2,319, 1,991 and 1,400 steps) and member 3 reached the limit. The rule fixed the limit before
  the fits, so the scores stand as they are; a packaged fit should raise the limit or say which members stopped.
- **2024-25 has now been seen three times** (ideas 10, 12 and here), so this confirmation is weaker than a first look. 2025-26 stays unscored.
- **Fives right** moves less than log loss: on 2023-24 EP gets more fives right than WE (0.7797 against 0.7785).
- Nothing is stored or in service from this log. A stored version needs the window's inputs in the package (each player's last ten team games),
  the five members' weights, a forward pass the nightly run can make, the rotation model's reader and its trial, and the owner's decision.

**Packaging, 1 January 2027.** The form is in the package, with no PyTorch (`docs/depth_chart.tex`, "The window" and "The team's last ten games,
read by the pair network"):

- `history.window` builds each listed player's window in the walk, from the box score and the inactive list. On all 16,577 openings it equals the
  experiment's sequences exactly.
- `net.Net` holds the window's weights ($U$, $f$, $P_e$) and `net.fit_window` fits them with an exact gradient in numpy. On 300 openings its
  gradient agrees with the experiment's (automatic differentiation) to 4e-9 on the window's weights; the only larger difference, 1e-5, is in the
  weights of the whole five, whose sums the package has always taken in single precision.
- With the experiment's fitted weights, the package's own forward pass (`chart.score`) gives 1.0631 for member 0 and **1.0450 and 0.7207 fives
  right for WE** on 2024-25, the confirmed numbers.
- A chart with a window writes `history_window.parquet` and `current_window.parquet` (and, for past states, `state_history_window.parquet`):
  the sixty numbers for every row of `history` and `current`, with the games' dates. For the chart in service, the code before and after these
  changes writes the same eight tables exactly.
- `scripts/fit.py --form window_ensemble` fits the ensemble and then each member's window; `--start <version>` takes a stored ensemble's
  members as the starting fits, and refuses one fitted to other tables than the hub holds now.

**The hub's tables moved under the fits.** Late on 31 December the hub rebuilt its stints with estimated fives in a few team-periods it had left empty.
Sacramento's side of game 0021800920 (27 February 2019) became a complete rotation, so there are 14,118 fitted openings, not 14,117, and the
counted inputs of every later game move a little (chances to start by up to 0.53 in 2018-19 rows, under 3e-6 from 2023-24 on). The experiment's
fits above were all made before the rebuild. `2026-12-30_ensemble` was fitted to the earlier tables, so it cannot be the start of the stored window
fits: both stages are fitted again on today's tables, as `2027-01-01_ensemble` and `2027-01-01_window_ensemble`. The stored version is therefore not
the experiment's fit to the last digit; its own 2024-25 scores are in its `provenance.json`.

**Stored, 1 January 2027.** `scripts/fit.py --form ensemble`, then `--form window_ensemble --start 2027-01-01_ensemble`, each fitted to the 14,118
openings of 2018-19 to 2023-24 and scored once on the 2,460 of 2024-25. Log loss by opening, from each version's `provenance.json`:

| version | all | five right | a starter of the last game missing (777) | all five there, five changed (552) | all five there, unchanged (1,131) |
|---|---|---|---|---|---|
| `2026-12-28_pair_net`, in service | 1.0768 | 0.7089 | 1.9398 | 1.7667 | 0.1473 |
| `2027-01-01_ensemble` | 1.0577 | 0.7150 | 1.8886 | 1.7492 | 0.1494 |
| `2027-01-01_window_ensemble` | **1.0440** | **0.7175** | 1.8748 | 1.7150 | 0.1457 |

- The stored fit repeats the experiment: 1.0440 against its 1.0450, and 0.0137 below the stored ensemble against its 0.0118. Against the chart in
  service it is −0.0328 (the experiment: −0.0318). Fives right are 0.7175 against the experiment's 0.7207, eight openings fewer; the intervals
  above are the experiment's, and none was drawn again for the stored pair.
- By half: 0.9651 to 31 January and 1.1520 from 1 February (the stored ensemble 0.9760 and 1.1696; the chart in service 0.9915 and 1.1937).
- The gain over the stored ensemble is largest where the five changed with all five of the last game there (−0.034), then where a starter of the
  last game is missing (−0.014); unchanged fives −0.004.
- Convergence: the five pair-network fits all converged (1,975, 2,851, 1,588, 2,982 and 1,435 steps). Of the window fits, members 1 to 4 converged
  (1,738, 1,348, 2,682 and 2,646 steps) and member 0 stopped at the limit of 3,000 steps, its loss (0.9265) the second lowest of the five. The limit
  was left as the rule fixed it.
- It is stored, not in service.

**Trial build, 1 January 2027.** The nightly tables with the stored chart, in scratch
(`~/.cache/nba_depth_chart/experiments/trial/window_ensemble/nba_depth_chart/2026-12-31_e485efb0c7b0`), from the same hub tables as the build in
service of that morning (`2026-12-31_ab1b8cea272e`):

- The in-game tables and both laws are equal to that build's (`change.json` the same bytes). Only the chart's own columns differ: `priority` and
  `p_start` in `history`; those and `p_start_all_available` in `current`; `p_start_in` and `p_start_in_without_out` in `replacements`;
  `out_starts`, `in_starts` and `p_enter` in `entries`.
- Two new files, `history_window.parquet` (341,831 rows, 74 columns) and `current_window.parquet` (525 rows, 73 columns), row for row beside
  `history` and `current`. The hub declared them that day, with the ensemble's form of `chart.json`, and its check passes on this build. At its
  request the files' dates are written as `datetime64[us]`, as `history`'s; a first build (`2026-12-31_a2622d68212d`) had them in nanoseconds and
  is otherwise equal, value for value.
- The hub has not declared a past state's window files (`state_history_window.parquet`): ask before writing such a state to its folder.
- The rotation model has the path and the formula. Its reader and its opening-law trial wait for its user.
- Not built: a 2024-25 past state with this chart. `scripts/state_history.py` refuses a chart that is not in service while the every-change
  law is in service.
- `scripts/describe.py` now writes an ensemble member by member, with the window's weights, so a promotion can write
  `docs/production_model.md`.

Still to come: the rotation model's results, and the owner's decision.

## Next (planned 28 December 2026)

On 28 December 2026 the user approved ideas 8 to 12 of the table, to be tried under the same rule as the others: the form chosen
on 2023-24 (fitted to 2018-19 to 2022-23) under a rule written before scoring, confirmed once on 2024-25, then scored by the
rotation model and the game engine before any promotion. The order: 8 (approved earlier as the second half of "both, chart
first"), then the check 9, then 10, 11 and 12.

Where the loss is (the chart in service, 2024-25): a starter of the last game missing 1.94, the five changed with everyone there
1.77, the five unchanged 0.15. What failed before points the way: linear context terms (idea 3), the player network alone and a
network over the whole five (idea 7) gained nothing measurable; the pair network did.

**A possible input, noted 29 December 2026.** The rotation model found that 77% of exits within 30 seconds of a foul take effect in the foul's own second (87% for a foul into trouble). The every-change law's foul inputs are the bench candidates' and count every foul they committed, their exit's second included, so they miss nothing. But the law does not know why a player left: a leaver in foul trouble may be replaced like for like, a resting starter come back sooner. The leavers' fouls, counted through the change's own second, would be the input.

**Catalogued for after 8 to 12** (the user, 28 December 2026), each blocked for a stated reason:

- **Text from injury reports or news.** The hub has pregame lineups only from 19 December 2026 (`lineups_pregame`, live only),
  so there is no history to fit on. Revisit when a season of them has been collected.
- **Coach-specific terms.** The hub has no usable data on past coaches. Revisit if it gains a coach for every past team-game.
- **Per-player embeddings.** They would break the rule that no player has a weight of his own, and a new player would start
  cold. Revisit only as embeddings computed from a player's record (amortized), not free weights.

**A candidate input, catalogued 30 December 2026** (the user; not blocked, to be tried under its own rule after ideas 11 and 12):

- **What a team has left to play for.** The game engine's session reports that, in a team's last 7 games against its own
  midseason (box scores 2021-22 to 2024-25), 2.1 fewer of its five best players play when it cannot reach tenth place, 1.0 fewer
  when its top-six place is settled, and 0.3 fewer when it is still in the race. The simulated minutes, which use this chart through
  the rotation model, keep the usual order too closely for teams out of the race (slope of played on simulated 0.70, against 0.95 in
  the race). Its tables are in `~/Dropbox/nba_game_engine/docs/loop.md`, "What a team has left to play for".
  - A star rested with a DNP for a reason other than the coach's decision is already out of the available set (`dnp_reason_out`), so
    part of this reaches the chart through who can play.
  - What could be missing is a team out of the race starting its young players over its veterans when everyone can play.
  - The input would be the team's stakes as of the game: games left, and whether tenth place or its top-six place can still change.
    These are counted from the hub's game results before that date, so no result reaches its own game.
  - It would enter as a context on the starting-order inputs, for example the stakes times the long start rate and times the long
    minutes (the chart has no input for a player's age or years in the league).
  - The rotation model is adding the stakes to its minutes network; tell it before the chart takes them, so the two are not
    counted twice.

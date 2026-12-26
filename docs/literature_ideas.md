# Ideas from the literature: a log (from 25 December 2026)

Aaron John Danielson, Portal Pivot Machine Learning

A scan of the literature on choice among sets, ranking and forecast combination (25 December 2026) gave six leads. They are
tried here one at a time. Each form is chosen on 2023-24, fitted to 2018-19 to 2022-23, under a rule written down before
scoring; what is chosen is confirmed once on 2024-25. Kept is what predicts rotations better, here or in the rotation
model's simulated games.

| | idea | source | status |
|---|---|---|---|
| 1 | pairs who come in together | set-choice models with pair terms | kept: `2026-12-25_together` (−0.033 on 2024-25; `docs/method.md`) |
| 2 | blend chart versions (stacking) | Yao, Vehtari, Simpson and Gelman 2018 | not kept: no form beat the chart in service on 2023-24 |
| 3 | context effects for who starts | Seshadri, Peysakhovich and Ugander 2019; Tomlinson and Benson 2021 | not kept: at most −0.0007 on 2023-24, interval across zero |
| 4 | each player's clock (timing of changes) | the rotation model's backtest | not taken: the rotation model already has each player's minute profile |
| 5 | the whole five's roles (log-determinant) | Gartrell, Paquet and Koenigstein 2019 | not kept: −0.0021 on 2023-24, interval just across zero |
| 6 | standing that drifts; copying recent fives | Glickman 1993; Benson, Kumar and Tomkins 2018 | not kept: no gain on 2023-24 |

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

# From two entry laws to one: a plan (24 December 2026; updated 25 December; status 31 December)

Aaron John Danielson, Portal Pivot Machine Learning

## Where we are

Two laws answer "who comes in when players go out":

- **The law in service** (`2026-12-23_entry`) covers only a starter's first exit in a game. The bench is the
  non-starters, and its 13 inputs are counted before the game.
- **The every-change law** (`change.py`; in service beside the entry law since 29 December 2026, as
  `2026-12-29_change_net` since 30 December) covers every regulation change: re-entries, bench for bench, and period starts.
  - The bench is every available player off the court, less those fouled out or ejected.
  - Its inputs are the same 13, plus the game's state at that second (started, played, rest, minutes left of the
    player's usual, swapping back, how late it is, period start), fouls, and the score margin.
  - Every weight has a copy for each kind of change: first exits, period starts, bench only, and both.
  - Versions: `2026-12-24_every_change` (BB, step 8), then `2026-12-25_margin` (G4, with the score, step 9), then
    `2026-12-25_together` (P2, with pairs who come in together, step 10), then `2026-12-26_starter_copy` (B1, a copy of the
    weights for a bench player who started the game, step 11).
  - The text below "Where we are" keeps the record as it was on 24 December; the steps carry what followed.
- **For now we keep both:** the entry law for first exits, the every-change law for every other change. Both are in service
  and every build carries both laws' scores, so a starter's first exit is still answered twice; making them one is this plan.

On 2023-24, fitted to 2018-19 .. 2022-23 (`experiments` record to follow):

| | every change (46,052) | first exits (6,062), the law in service's bench |
|---|---:|---:|
| law in service | — | **0.907** |
| every-change law, 13 inputs | 1.578 | 0.999 |
| + game state | 1.512 | 1.055 |
| + first-exit weights | **1.452** | 0.918 |

A single law has to close the remaining 0.011 on first exits while keeping its gains everywhere else.
The weakest kind of change is bench for bench: 2,718 changes, 11% of sets right.

## What "one law" must achieve (fixed before any form is scored)

**Splits.** Fit to 2018-19 .. 2022-23 and choose on 2023-24. Confirm the chosen form once on 2024-25. Never
score 2025-26.

**On first exits.** The single law is no worse than the law in service: the paired difference over team-games
has a 90% upper bound of +0.002 or less.

**Everywhere else.** It beats the every-change law that is kept today: the interval lies below 0, and no group of
changes by who left (starters with a first exit, starters later, bench only, both, period start) gets worse by more
than 0.005. *Restated by the user on 24 December.* It first read "no kind of change", with kinds that depend on who
came in. A sharper forecast of whether a starter comes back moves loss between such kinds, so a better law could
fail it. Who left is known at the change.

**Its weights.** Signs match the force they carry, and no weight flips between the two training windows
(2018-19 .. 2022-23, where the form is chosen, and 2018-19 .. 2023-24, the fit that is stored).

## Steps

1. **Diagnose the 0.011.**
   - Get the paired interval.
   - Split by number out, period and time since tip-off.
   - Measure the probability the every-change law gives to starters who have left (the law in service never
     offers them). If that is where the loss lies, the cause is the difference in who may come in, not the
     weights.
2. **Make the events agree.**
   - The every-change law's first-exit weights are also fitted on period starts, and on changes where another
     starter comes back. Give those their own indicator, so the first-exit weights see only what the law in
     service sees.
   - Refit `league_fill` on the training seasons only. Today's value includes 2023-24.

   **Steps 1-2, done 24 December.** One walk, `league_fill` from 2018-19 .. 2022-23, fouls in. Every one of the
   law in service's 37,234 first exits is matched to a change of the every-change law, same bench. On its 6,062 of
   2023-24, against the law in service (0.906):
   - The gap is real: +0.010 [+0.008, +0.013], almost all on one-out changes (+0.014).
   - Not the bench: the comparison already offers only the law in service's bench. On the full bench, starters who
     have left get 11% of the chance, but that is a different question.
   - Not the events: taking period starts out of the first-exit copy changes first exits by 0.000. It costs period
     starts +0.035, and a copy of their own gives them −0.025 instead.
   - Not `league_fill`: training seasons only moves the law in service 0.9066 → 0.906 and the every-change law
     by as little.
   - **The ridge.** The first-exit weights are a copy, and the ridge pulls each copy towards the shared weight. The
     law in service needs large weights (backup, `edge`, 3.3; recent minutes, `minutes_short_48`, 3.7). With a tenth of the ridge the
     every-change law beats it: −0.003 [−0.006, −0.001], and −0.005 on every change. That passes the first-exit
     gate, but period starts get worse (+0.060) and so does bench for bench (+0.013).
   - Even a law fitted on the law in service's own events only gains 0.002 from game state (`M4_g`), and nothing
     from fouls. So one law can match the law in service on first exits and gain a little, but not much more.

   Scratch: `entry_all/entry_diag.py`, `entry_diag.json`. Next: the period-start copy with a smaller ridge, the
   ridge on the copies only, and a small grid, judged by the gates.

   **The ridge and a period-start copy, done 24 December** (`entry_ridge.py`). These forms have the first-exit copy
   (not at period starts) and a period-start copy, with ridges on the shared weights and on the copies. Every one
   passes the first-exit gate and the every-change gate. Every one fails "no kind worse by more than 0.005"
   because bench for bench gets worse by 0.015 to 0.029. The best compromise is 1e-3 shared and 1e-5 copies:
   - first exits 0.900, −0.006 [−0.009, −0.002] against the law in service;
   - every change 1.409, −0.022 [−0.024, −0.020] against today's every-change law;
   - period starts −0.059, starters' first exits −0.046, a starter comes back −0.018, bench for bench +0.016.

   **Strength by kind (`entry_kinds.py`, 2023-24, that form).** Each change's loss splits exactly into "a starter
   or a bench player?" and "which one, given that?". The minutes rule takes the bench players with the most usual
   minutes of the right kind.

   | change | n | set right | entrant first / in top 3 (one for one) | which one: law vs minutes rule | starter-or-bench loss |
   |---|---:|---:|---:|---:|---:|
   | bench in for starter, first exit | 6,039 | 66% | 71% / 94% | 70% vs 52% | 0.13 |
   | bench in for starter, later exit | 10,514 | 53% | 56% / 88% | 62% vs 45% | 0.27 |
   | starter in for bench | 10,371 | 69% | 70% / 96% | 73% vs 56% | 0.27 |
   | bench for bench | 2,718 | 12% | 12% / 58% | 55% vs 46% | **1.48** |

   Bench for bench is weak because the law expects a starter to come back, not because it picks the wrong
   reserve. Next: a copy of the weights for changes where only bench players leave, which is known at the change.

   **Bench-left and both-left copies, done 24 December** (`entry_ridge.py`, `entry_left_kinds.json`). Against
   today's every-change law (M0), every change:
   - bench-left copy: −0.030 [−0.032, −0.028];
   - bench-left and both-left copies (`BB_1e-3_1e-5`): **−0.042 [−0.045, −0.039]**, 1.431 → 1.389.

   On first exits, BB is −0.005 [−0.009, −0.002] against the law in service. Bench for bench gets worse by 0.056,
   so the kind gate fails harder. But that gate's kinds are chosen by who came in: a sharper forecast of whether a
   starter comes back moves loss from "a starter comes back" to "bench for bench". Judged by who left, which is
   known at the change, BB is better in every group:

   | who left | n | minus M0 (90%) |
   |---|---:|---|
   | starters, one's first exit | 7,789 | −0.068 [−0.074, −0.062] |
   | starters, later | 14,944 | −0.006 [−0.009, −0.003] |
   | bench only | 13,478 | −0.017 [−0.021, −0.014] |
   | both | 4,108 | −0.180 [−0.203, −0.158] |
   | period start | 5,733 | −0.059 [−0.070, −0.048] |

   Whether to restate the kind gate by who left is the user's decision: the gate was fixed before scoring.
   Still to check: weight signs across two training windows, then confirm once on 2024-25.

   **Gate restated by who left (the user, 24 December): BB passes it.** **Weight signs, done 24 December**
   (`entry_signs.py`, `entry_signs.json`). BB was fitted again to 2018-19 .. 2023-24, with nothing scored. In each
   of the five regimes, the effective weight is the shared weight plus that regime's copy.
   - 6 of 120 effective weights change sign, all smaller than 0.1. Five of them are the period-start indicator
     outside period starts, where it is always zero. The largest change of any weight is 0.47, on a weight of 2.4
     (starter, late in the game, at first exits).
   - The clear forces point the right way in every regime and both windows: subs-in-for rate, position match,
     backup, shares the floor and swap back are positive; same spot and foul trouble are negative.
   - Some inputs move together, so they are read as combinations. Recent minutes plus minutes still owed (the
     player's usual minutes) is positive in four regimes, from +0.4 to +5.6. When only bench players leave, it is
     about zero (+0.07, then −0.03). There, what counts is minutes already played (+3.5 per 48): the starters come
     back.

   BB passes every gate on 2023-24.

   **Confirmed on 2024-25 (the user's go-ahead, 24 December): BB passes every gate** (`entry_confirm.py`,
   `entry_confirm.json`). All three forms were fitted to 2018-19 .. 2023-24 with the constants in service, and
   2024-25 was scored once. The law in service's form, refitted, scores 0.9452, exactly the stored law's.

   | gate | 2024-25 | 90% interval | passes |
   |---|---:|---|---|
   | first exits (6,032): BB − law in service, upper bound ≤ +0.002 | −0.003 (0.9422 against 0.9452) | [−0.0073, +0.0013] | yes |
   | every change (47,444): BB − every-change law | −0.039 (1.4119 against 1.451) | [−0.042, −0.036] | yes |
   | no group by who left worse by more than 0.005 | worst −0.004 | see below | yes |

   | who left | changes | BB − every-change law (90%) | set right |
   |---|---:|---|---:|
   | starters, a first exit | 7,663 | −0.066 [−0.072, −0.060] | 62% |
   | starters, later | 15,714 | −0.004 [−0.007, −0.001] | 52% |
   | bench only | 13,423 | −0.019 [−0.022, −0.015] | 55% |
   | both | 4,628 | −0.135 [−0.155, −0.115] | 43% |
   | period start | 6,016 | −0.068 [−0.079, −0.057] | 53% |

   By who came in (not a gate), BB is worse in two kinds: bench for bench, +0.027 [+0.015, +0.039] (2,946
   changes, 15% of sets right), and starter for starter, +0.020 [+0.013, +0.027]. Both are re-entries late in a
   game, where the score margin, not yet an input, is the likeliest missing force (step 6). With the score (step 9),
   bench for bench improves by −0.28 on 2023-24.
3. **Regimes from what is known at the change, never from who came in.**
   - The first-exit indicator.
   - The period, and seconds into it.
   - How many starters are on court.
   - A period start.
   - Weights vary by regime as a few interactions or a smooth function of time, not a full copy of every weight.
4. **Rest and rotation habits, player by player.** From each player's history:
   - the player's usual stint and usual rest;
   - how far the player is past that usual rest ("due back");
   - the player's usual minutes by this point of the game, against the minutes already played.

   Coaches bring players back on a clock of their own, not the league's.
5. **Bench for bench.**
   - The second unit's bond: coupling between the entrant and the reserves on court, taken from the margin-free
     coupling of the attraction–repulsion plan (3.1), not plain lift.
   - The leavers' usual stint end.
6. **Game state from the hub** (score margin, personal fouls; play-by-play has both). Done: fouls in step 6a, the
   score in step 9, both read through `hub.py` from the play-by-play files `spoke.toml` names.
   - Foul trouble and blowouts both change who comes in.
   - Rest in a blowout is player-specific: a protected star rests, others may keep playing.
7. **Fills inside the law.** The comparison of 24 December, no split minus today's split by position (positive
   means no split is worse):
   - every change: +0.005 [+0.004, +0.006];
   - first exits: +0.016;
   - three or more out: −0.039 [−0.046, −0.031];
   - starters out, bench in: −0.011.

   So keep today's count, and test both counts side by side as separate inputs. Done, same day:
   - every change: −0.0005 [−0.0008, −0.0003];
   - first exits, the law in service's form: −0.0039 [−0.0050, −0.0028];
   - three or more out: +0.007.

   That is just short of the rule for two inputs (0.004). No split's gain on big changes is lost because one set
   of weights serves every size of change. Next: weights that vary with how many go out, which is known at the
   change.
6a. **Fouls (moved ahead, the user, 24 December). Done, kept.** The personal fouls are the rotation model's, read
   through `hub.actions`.
   - Players with six fouls or ejected are off the bench: −0.007 [−0.009, −0.006].
   - Each bench player gets foul inputs (fouls / 6, fouls beyond the period's number, five fouls): a further −0.014.
   - Every change, 1.452 → 1.431: −0.021 [−0.023, −0.019].
   - First exits: unchanged. The 0.011 gap is still open, so steps 1–2 come next.
8. **Confirm and build.**
   - Confirm on 2024-25. Done: BB passes (step 2).
   - Fit as a new version (never overwriting one), with new names at the end of the law's lists. Done, 24 December (the user's
     go-ahead): `2026-12-24_every_change` (`change.py`, `scripts/fit_change.py`), not in service, with a parity file of 200 changes.
   - Promote only when the user decides.
9. **The score (the user, 25 December). Done, kept: `2026-12-25_margin`.** BB missed late re-entries (bench for bench, starter for
   starter), and the score margin was the likely missing input.
   - The margin d: the team's score less the other's after the last scoring action at a second before the change. With
     g = min(|d|, 30)/10 and late = t/2880, the candidate inputs: `gap_started` (started × g), `gap_late_started` (× late),
     `gap_late_minutes` (minutes_long_48 × g × late), `lead_late_started` (started × clip(d, −30, 30)/10 × late),
     `close_q4_started` (started, in the fourth quarter within 6 points). Each with its regime copies.
   - Forms: G1 (the first two), G2 (G1 + `gap_late_minutes`), G3 (G2 + `lead_late_started`), G4 (G2 + `close_q4_started`).
   - Rule, fixed before scoring: among forms whose every-change difference from BB has a 90% interval below zero, the lowest 2023-24
     log loss, preferring the simpler within 0.001; first exits no worse than +0.002 (upper bound).
   - 2023-24 (BB 1.3889): G1 1.3657, G2 1.3445, G3 1.3445, G4 1.3390 (−0.050 [−0.054, −0.046]); all pass; G4 chosen; first exits
     −0.0002 [−0.0006, +0.0001]. G4 by who left: bench only −0.064, both −0.172, later starter exits −0.034, period starts −0.040.
     By who came in: bench for bench −0.28, mixed −0.10, starter for starter −0.018. Fourth quarter −0.15: over 15 points −0.44,
     within 6 −0.10, 7 to 15 +0.021 (worse; no input of its own).
   - Confirmed on 2024-25 (rule fixed before scoring: interval below zero, first exits ≤ +0.002): 1.3612 against BB's 1.4119,
     −0.051 [−0.055, −0.047]; first exits −0.0002 [−0.0006, +0.0002]; bench only −0.055, both −0.197, later −0.036, period starts −0.033.
   - Built (the user's go-ahead): `MARGIN` at the end of `change.BASE`, `hub.scores`, `change.margins`; `Change.load` reads the
     earlier version with zero weight on the score.
10. **Players who come in together (the user, 25 December, from a scan of the literature). Done, kept: `2026-12-25_together`.**
   A set's score was the sum of its players' scores, so nothing was scored between two who come in together.
   - Pair inputs: the stay inputs between the two, counted before the game and the same both ways (`lift`, `conflict`, `bigs`,
     `guards`); and `left_together`, read from the game: both last left the court at the same second.
   - Forms: P0 (G4 refitted, 1.3390), P1 (the four, shared weights), P2 (P1 with regime copies), P3 (P2 + `left_together`).
   - Rule, fixed before scoring: as in step 9, against P0.
   - 2023-24: P1 1.3092, P2 1.3078 (−0.031 [−0.034, −0.029]), P3 1.3074; all pass; P2 chosen (P3 within 0.001); first exits
     −0.015 [−0.019, −0.010]. By number in: one −0.0004 (no pair), two −0.046, three or more −0.23. By who came in: bench for
     bench −0.10, mixed −0.079, starter for starter −0.019. Fourth quarter, 7 to 15 points: −0.076, the band G4 left worse.
   - Confirmed on 2024-25 (rule written down before the fit: interval below zero, first exits ≤ +0.002): 1.3286 against G4's
     1.3612, −0.033 [−0.035, −0.030]; first exits −0.017 [−0.020, −0.013]; later −0.025, bench only −0.013, both −0.137,
     period starts −0.037.
   - The pairs' weights: two who share the floor come in together more readily (except at first exits); two of the same spot, and
     two bigs, less readily, most at first exits.
   - Built (the user's go-ahead): `change.TOGETHER`, 20 weights after the players' 140; chances over every set (`set_chances`);
     `Change.load` reads earlier versions with zero pair weights, and their parity files still hold exactly. The parity file
     lists each change's nonzero pair inputs.
11. **A starter on the bench (the user, 26 December). Done, kept: `2026-12-26_starter_copy`.** The rotation model found the pairs
   version worse where one comes in (+0.0043); one set of player weights served starters coming back and players who did not start.
   - Forms: a copy of the 28 weights times `started`, at every change (B1), only where bench players alone left (B2), both (B3);
     the copies' ridge 1e-5. Rule, fixed before scoring: as in step 10, against P2.
   - 2023-24: B1 1.2908 (−0.0169 [−0.0185, −0.0154]), B2 1.3023, B3 1.2901 (not converged); all pass; B1 chosen; first exits
     −0.0069. One in −0.014, two or more −0.023; a starter for a bench player −0.009, bench for bench −0.040, starter for starter
     −0.045. A check with no copy gave P2's loss on every change exactly.
   - Confirmed on 2024-25 (rule written down before the fit): 1.3151 against 1.3286, −0.0136 [−0.0151, −0.0120]; first exits
     −0.0074 [−0.0088, −0.0059]; later −0.016, bench only −0.014, both −0.026, period starts −0.004 [−0.010, +0.001].
   - The copy's largest weights: rest +3.8, minutes still owed −2.3, the score late −2.3, plays when available −2.2.
   - Built (the user's go-ahead): `change.STARTER`, 28 weights after the pairs' 20; `Change.scores`; `Change.load` reads the
     earlier versions with a zero copy, and their parity files still hold exactly; the solver's step limit is 2,000.

## Terms

Basketball terms, with the code names the experiments use. For a pair, j is the player who might come in, i one who goes
out, c a teammate who stays on the floor. Counted before the game (as in the specification, appendix C):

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

The game's state at the change (the every-change law only, not in service):

| term | code names | what it measures |
|---|---|---|
| started | `started` | the player started the game |
| has played | `played` | the player has been on the floor in this game |
| rest | `log_rest` | time on the bench since the end of the player's last stint, $\log(1 + t) / \log 2881$ for $t$ seconds; zero if the player has not played |
| minutes still owed | `budget_left` | the player's recent minutes less what the player has played so far, $/\,48$ |
| swap back | `swap_back` | the player went to the bench at the very second one of those now leaving came in |
| starter, late in the game | `late_starter` | started $\times$ the share of regulation gone |
| period start | `ps_started`, `ps_played` | started, or has played, at a period's first second |
| fouls | `fouls6` | personal fouls so far $/\,6$ |
| foul trouble | `foul_trouble` | fouls beyond the period's number, $\max(0,\ \text{fouls} - \text{period})$: more than 1 in the 1st, 2 in the 2nd, 3 in the 3rd, 4 in the 4th |
| five fouls | `five_fouls` | five fouls |
| margin, starter | `gap_started` | started × the size of the score margin (capped at 30) / 10 |
| margin late, starter | `gap_late_started` | the same × the share of regulation gone |
| margin late, minutes | `gap_late_minutes` | the player's minutes / 48 × the margin's size / 10 × the share of regulation gone |
| close fourth quarter, starter | `close_q4_started` | started, in the fourth quarter with the margin within 6 |
| fouled out | (off the bench) | six fouls or ejected: cannot come in |

Between two bench players who come in together (`2026-12-25_together`), counted before the game, the same both ways:

| term | code names | what it measures |
|---|---|---|
| two who share the floor | `together:lift` | the two have been on the floor together more than their minutes alone would give (`lift` between them) |
| two of the same spot | `together:conflict` | close positions, and seldom on the floor together (`conflict` between them) |
| two bigs, two guards | `together:bigs`, `together:guards` | both are bigs, or both guards |

## What it changes for the rotation model

The law in service is read through tables computed before the game: `history_replacements` gives each pair's
leave and stay scores, and `history_own` gives each player's own score. Game-state inputs cannot be computed
before the game. So a single law means the rotation model's in-game step must:

- compute the game-state inputs from its own simulated game;
- apply weights we publish for them;
- use definitions we document exactly.

Agreed with that session on 24 December:
- (a) We publish static scores under the every-change weights in new pregame columns or a table, declared with the
  hub first.
- (b)–(d) We document the game-state and foul definitions and publish their weights in `entry.json`; that session
  computes the state inputs itself.
- We publish `minutes_short` per player per team-game.
- We provide one parity fixture of observed changes.

Two edges for the specification:
- In its simulation, disqualification comes only from a sixth foul (no ejections).
- When a team is depleted, its simulator readmits a fouled-out player, whom our bench would exclude. That happens
  only at forced changes, where it keeps its uncorrected law.

With the score (`2026-12-25_margin`, 25 December):
- That session computes the margin before each change itself: from the observed play-by-play when it measures
  observed changes, and from each simulated game's own margin path in simulation.
- `gap_late_minutes` needs each player's `minutes_long_48` before the game. `entries` has it for the next game;
  for past games, `history_own` would need it as a new column.
- Its copy of the law's loader expects the foul inputs last, so it refuses the new version until it changes.
- Its user decided to measure G4 against BB. Trial tables for 2024-25 under each version's weights are in this
  session's scratch area, not stored and not declared.

With pairs (`2026-12-25_together`, 25 December):
- A set's score adds a term for each pair in it, so the chance of each player can no longer be read from the players' scores
  alone (the shortcut through elementary symmetric polynomials holds only without pairs). Chances need every set of the bench
  enumerated: at most C(13, 5) = 1,287 sets.
- Each pair's term is a pregame score per block, like `stay_score`: the trial table for 2024-25 adds `together_score_<block>`
  to `history_replacements`.

With the starter copy (`2026-12-26_starter_copy`, 26 December):
- A bench player who started the game adds the copy to his weights. In the trial table each pregame score gains a block
  `starter` (`leave_score_starter`, `stay_score_starter`, `own_score_starter`), counted for players whose `started` is 1.

That changes the interface. Before building, agree it with the rotation model's session, and declare any new
file or column with the hub. Until then the pregame tables stay as they are.

## Cost

| Steps | Cost |
|---|---|
| 1–2 | an afternoon: the events are cached, and a fit takes a few minutes |
| 3–5 | a day: new counts in the experiment's walk |
| 6 | a hub read and the hub's declaration |
| 8 | half a day, plus coordination with the rotation model |
| 9 | five fits of 1.5 hours in parallel, then a stored fit of 1.5 hours |
| 10 | a walk of the events with pair inputs, four fits of 20 minutes, then a stored fit of an hour |
| 11 | four fits of 3 hours in parallel on the cached events, then a stored fit of an hour |

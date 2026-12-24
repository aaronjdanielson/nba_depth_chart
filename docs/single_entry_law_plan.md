# From two entry laws to one: a plan (24 December 2026)

Aaron John Danielson, Portal Pivot Machine Learning

## Where we are

Two laws answer "who comes in when players go out":

- **The law in service** (`2026-12-23_entry`) covers only a starter's first exit in a game. The bench is the
  non-starters, and its 13 inputs are counted before the game.
- **The every-change law** (an experiment, not in the package) covers every regulation change: re-entries,
  bench for bench, and period starts.
  - The bench is every available player off the court.
  - Its inputs are the same 13, plus the game's state at that second (started, played, rest, minutes left of the
    player's usual, swapping back, how late it is, period start).
  - Every weight is allowed to differ when one of the leavers is a starter leaving for the first time.
- **For now we keep both:** the law in service for first exits, the every-change law for every other change.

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

**Everywhere else.** It beats the every-change law that is kept today: the interval lies below 0, and no kind
of change gets worse by more than 0.005.

**Its weights.** Signs match the force they carry, and no weight flips between the two training windows.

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
3. **Regimes from what is known at the change, never from who came in.**
   - The first-exit indicator.
   - The period, and seconds into it.
   - How many starters are on court.
   - A period start.
   - Weights vary by regime as a few interactions or a smooth function of time, not a full copy of every weight.
4. **Rest and rotation habits, player by player.** From each player's history:
   - his usual stint and usual rest;
   - how far he is past his usual rest ("due back");
   - his usual minutes by this point of the game, against the minutes he has played.

   Coaches bring players back on a clock of their own, not the league's.
5. **Bench for bench.**
   - The second unit's bond: coupling between the entrant and the reserves on court, taken from the margin-free
     coupling of the attraction–repulsion plan (3.1), not plain lift.
   - The leavers' usual stint end.
6. **Game state from the hub** (score margin, personal fouls; play-by-play has both). Only if steps 1–5 leave the
   gap open, because it needs a new read declared in `hub.py` and `spoke.toml`.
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
   - Confirm on 2024-25.
   - Fit as a new version (never overwriting one), with new names at the end of the law's lists.
   - Promote only when the user decides.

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

That changes the interface. Before building, agree it with the rotation model's session, and declare any new
file or column with the hub. Until then the pregame tables stay as they are.

## Cost

| Steps | Cost |
|---|---|
| 1–2 | an afternoon: the events are cached, and a fit takes a few minutes |
| 3–5 | a day: new counts in the experiment's walk |
| 6 | a hub read and the hub's declaration |
| 8 | half a day, plus coordination with the rotation model |

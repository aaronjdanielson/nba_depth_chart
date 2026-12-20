# nba_depth_chart

## Question

Who is ahead of whom on an NBA roster, who starts for any set of available players, and who comes in when a given player goes out?

## Status

In service (here only; nothing reads it yet): chart `2026-12-19_replacement`. It gives every five of the available players a
probability of starting, from each player's record, their position, the opponent, and who has replaced whom.

Fitted to 14,117 openings of 2018-19 to 2023-24 and scored on the 2,460 of 2024-25. `plain` is the chart inside the rotation
model as of December 2026, reproduced here.

| 2024-25 | openings | log loss, plain | log loss, this | five right, plain | five right, this |
|---|---:|---:|---:|---:|---:|
| all | 2,460 | 1.479 | 1.375 | 63.8% | 66.1% |
| a starter of the last game missing | 758 | 2.636 | 2.400 | 32.2% | 38.0% |
| all five there, five changed | 571 | 2.278 | 2.254 | 41.9% | 42.2% |
| all five there, five unchanged | 1,131 | 0.301 | 0.245 | 96.0% | 96.9% |

When one starter is missing and the other four start, the player it ranks first takes the place 54.5% of the time (plain: 45.8%).

The nightly update takes about a minute and writes `history`, `current` and `replacements` to the hub's handoff folder.

## Known gaps

- It cannot see why a coach changes a five while everyone is available; there it is no better than before.
- A player who changes teams stays on the old team's list until the new team lists them for a game.
- Availability is what the box score and the inactive list say afterwards. Tonight's availability is the reader's to supply.
- Regular season only, from 2018-19. Games of 2025-26 and later are forecast but have not been scored.
- The rotation model still uses its own copy of the plain chart.

## Documents

- `docs/method.md`: the chart, the replacement history, how the inputs were chosen, and what did not help.
- `spoke.toml`: how to set up, test and run this spoke; what it reads and writes.
- `CLAUDE.md`: working rules for sessions.
- The spoke standard: `~/Dropbox/portal_pivot_db/docs/SPOKES.md`.

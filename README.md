# nba_depth_chart

## Question

Who is ahead of whom on an NBA roster, who starts for any set of available players, and who comes in when a given player goes out?

## Status

In service since 20 December 2026: chart `2026-12-20_depth_edge`. It gives every five of the available players a probability of
starting, from each player's record, their position, the opponent, who has replaced whom, and who stands behind whom on the depth
chart. The hub stores its builds; the rotation model is testing it as an input and still uses its own copy of the plain chart.

Fitted to 14,117 openings of 2018-19 to 2023-24 and scored on the 2,460 of 2024-25. `plain` is the chart inside the rotation
model as of December 2026, reproduced here; `19 Dec.` is the chart in service before this one, `2026-12-19_replacement`.

| 2024-25 | openings | log loss: plain | 19 Dec. | this | five right: plain | 19 Dec. | this |
|---|---:|---:|---:|---:|---:|---:|---:|
| all | 2,460 | 1.479 | 1.375 | 1.284 | 63.8% | 66.1% | 68.4% |
| a starter of the last game missing | 758 | 2.636 | 2.400 | 2.189 | 32.2% | 38.0% | 43.4% |
| all five there, five changed | 571 | 2.278 | 2.254 | 2.156 | 41.9% | 42.2% | 44.8% |
| all five there, five unchanged | 1,131 | 0.301 | 0.245 | 0.236 | 96.0% | 96.9% | 97.0% |

When one starter is missing and the other four start, the player it ranks first takes the place 58.5% of the time (19 Dec.: 54.5%;
plain: 46.0%).

The nightly update takes about a minute and writes `history`, `history_pairs`, `current` and `replacements` to the hub's handoff
folder (about 65 MB a build).

## Known gaps

- It cannot see why a coach changes a five while everyone is available: it is better there than before (2.156 against 2.254), but the loss is still above 2.
- The pair inputs describe habit, not intent: two players may have been kept apart by an injury or a trade and not by design.
- A player who changes teams stays on the old team's list until the new team lists them for a game.
- Availability is what the box score and the inactive list say afterwards. Tonight's availability is the reader's to supply.
- Regular season only, from 2018-19. Games of 2025-26 and later are forecast but have not been scored.
- The rotation model still uses its own copy of the plain chart; switching it to this chart is a separate decision.

## Documents

- `docs/depth_chart.pdf` (source `.tex`): the specification: the replacement graph, the law of the starting five, the weights, results and limits.
- `docs/method.md`: how the inputs were chosen, and what did not help.
- `docs/theory/depth_chart_theory.pdf` (source `.tex`): the theory behind the model, what the chart uses of it and what it does not, and the
  test of the inputs it suggested, which entered the chart on 20 December 2026. `docs/theory/experiments/`: the scripts of that test.
- `docs/archive/`: the document of the chart when it was part of the rotation model.
- `spoke.toml`: how to set up, test and run this spoke; what it reads and writes.
- `CLAUDE.md`: working rules for sessions.
- The spoke standard: `~/Dropbox/portal_pivot_db/docs/SPOKES.md`.

# nba_depth_chart

## Question

Who is ahead of whom on an NBA roster, who starts for any set of available players, and who comes in when a given player goes out?

## Status

In service since 20 December 2026: chart `2026-12-20_depth_edge`. It gives every five of the available players a probability of
starting, from each player's record, their position, the opponent, who has replaced whom, and who stands behind whom on the depth
chart. The hub stores its builds; the rotation model is testing it as an input and still uses its own copy of the plain chart.

Fitted beside it on the same day: `2026-12-20_recent_play`. It adds three kinds of input: how well each player has played lately
(game score and plus-minus from the box score), a starter's first game back from an absence, and who stands directly behind the
missing starters. On 2024-25 it lowers the log loss by a further 0.035 (90% interval 0.028 to 0.041). It awaits the decision to put
it in service (`scripts/promote.py`).

Fitted to 14,117 openings of 2018-19 to 2023-24 and scored on the 2,460 of 2024-25. `plain` is the chart inside the rotation
model as of December 2026, reproduced here; `19 Dec.` is `2026-12-19_replacement`, in service before the chart now in use.

| 2024-25 | openings | log loss: plain | 19 Dec. | in service | recent play | five right: plain | 19 Dec. | in service | recent play |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| all | 2,460 | 1.479 | 1.375 | 1.284 | 1.249 | 63.8% | 66.1% | 68.4% | 68.6% |
| a starter of the last game missing | 758 | 2.636 | 2.400 | 2.189 | 2.145 | 32.2% | 38.0% | 43.4% | 43.7% |
| all five there, five changed | 571 | 2.278 | 2.254 | 2.156 | 2.087 | 41.9% | 42.2% | 44.8% | 44.5% |
| all five there, five unchanged | 1,131 | 0.301 | 0.245 | 0.236 | 0.225 | 96.0% | 96.9% | 97.0% | 97.5% |

When one starter is missing and the other four start, the player the chart in service ranks first takes the place 58.5% of the time.
The chart of recent play gives the same 58.5%; 19 Dec. gives 54.5% and plain 46.0%.

The nightly update takes about a minute and writes `history`, `history_pairs`, `current` and `replacements` to the hub's handoff
folder. A build is about 65 MB with the chart in service, and 74 MB with the chart of recent play.

## Known gaps

- It cannot see why a coach changes a five while everyone is available: it is better there than before (2.156 against 2.254), but the loss is still above 2.
- The pair inputs describe habit, not intent: two players may have been kept apart by an injury or a trade and not by design.
- A player who changes teams stays on the old team's list until the new team lists them for a game.
- Availability is what the box score and the inactive list say afterwards. Tonight's availability is the reader's to supply.
- Regular season only, from 2018-19. Games of 2025-26 and later are forecast but have not been scored.
- The rotation model still uses its own copy of the plain chart; switching it to this chart is a separate decision.

## Documents

- `docs/depth_chart.pdf` (source `.tex`): the specification: the replacement graph, the law of the starting five, the weights, results and limits.
- `docs/production_model.md`: the chart in service. It gives every learned number to the last digit, the fixed numbers, how the
  chart was trained, and its scores. It is written by `scripts/describe.py`, and again by `scripts/promote.py` at each promotion.
- `docs/method.md`: how the inputs were chosen, and what did not help.
- `docs/theory/depth_chart_theory.pdf` (source `.tex`): the theory behind the model, what the chart uses of it and what it does not, and the
  test of the inputs it suggested, which entered the chart on 20 December 2026.
- `docs/theory/experiments/`: the scripts of that test, and of the chart of recent play (`recent_play_*`, `score_versions.py`,
  `first_game_back_2025.py`).
- `docs/archive/`: the document of the chart when it was part of the rotation model.
- `spoke.toml`: how to set up, test and run this spoke; what it reads and writes.
- `CLAUDE.md`: working rules for sessions.
- The spoke standard: `~/Dropbox/portal_pivot_db/docs/SPOKES.md`.

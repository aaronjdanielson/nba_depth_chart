# nba_depth_chart

## Question

Who is ahead of whom on an NBA roster, who starts for any set of available players, and who comes in when a given player goes out?

## Status

In service since 28 December 2026: chart `2026-12-28_pair_net`, the chart of 22 December (`2026-12-22_last_game`) with a pair
network fitted beside it (`net.py`). It gives every five of the available players a probability of starting, from each player's
record and recent play, their position, the opponent, who has replaced whom, who stands behind whom, what the team's last game
showed and the five as a whole; the network scores every pair of the five from both players' inputs and their history. A player the
box score marks DNP for a reason other than the coach's decision cannot play. The hub stores its builds; the rotation model reads
the chart for its opening law and refits that law on a new chart before it takes it.

Fitted to 14,117 openings of 2018-19 to 2023-24 and scored on the 2,460 of 2024-25, who could play counted as the hub's
`game_roster_status` counts it. `recent play` is `2026-12-21_recent_play_availability`, fitted the same way:

| 2024-25 | openings | log loss: recent play | 22 Dec. | in service |
|---|---:|---:|---:|---:|
| all | 2,460 | 1.1833 | 1.1016 | 1.0768 |
| a starter of the last game missing | 777 | 2.0988 | 1.9569 | 1.9398 |
| all five there, five changed | 552 | 1.9545 | 1.8300 | 1.7667 |
| all five there, five unchanged | 1,131 | 0.1779 | 0.1585 | 0.1473 |

The chart of 22 December cut the loss by 0.082 (90% interval 0.067 to 0.097) and the network by 0.025 more (0.012 to 0.038); the most
likely five is right 70.9% of the time. How: `docs/method.md`, "Every remaining avenue"; `docs/literature_ideas.md`, idea 7.

The charts before 21 December counted a player the box score marks DNP for an injury, rest, a suspension or personal reasons as
able to play, and benched. Counted that way (`plain` is the chart inside the rotation model as of December 2026, reproduced here;
`19 Dec.` is `2026-12-19_replacement` and `20 Dec.` is `2026-12-20_depth_edge`, in service before):

| 2024-25 | openings | log loss: plain | 19 Dec. | 20 Dec. | recent play | five right: plain | 19 Dec. | 20 Dec. | recent play |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| all | 2,460 | 1.479 | 1.375 | 1.284 | 1.249 | 63.8% | 66.1% | 68.4% | 68.6% |
| a starter of the last game missing | 758 | 2.636 | 2.400 | 2.189 | 2.145 | 32.2% | 38.0% | 43.4% | 43.7% |
| all five there, five changed | 571 | 2.278 | 2.254 | 2.156 | 2.087 | 41.9% | 42.2% | 44.8% | 44.5% |
| all five there, five unchanged | 1,131 | 0.301 | 0.245 | 0.236 | 0.225 | 96.0% | 96.9% | 97.0% | 97.5% |

When one starter is missing and the other four start, the player `20 Dec.` ranks first takes the place 58.5% of the time; `recent
play` gives the same, `19 Dec.` 54.5% and `plain` 46.0%. Counted correctly with the same weights, `20 Dec.` scores 1.229 and `recent
play` 1.194: most of the fall is measurement, as the labels were wrong.

The nightly update takes about a minute on an awake machine and writes `history`, `history_pairs`, `current`, `replacements` and the
entry law's three tables to the hub's handoff folder: about 670 MB a build (31 December 2026), 560 MB of it `history_replacements`, which holds both laws' scores and inputs before every played game. `scripts/state_history.py`, run when asked, writes
`current` and `replacements` as they stood before every past game (`nba_depth_chart_state`, 2024-25 first; `--postseason` adds the play-in and playoffs).

The entry law (`entry.py`, `2026-12-23_entry`, in service since 23 December 2026) says who comes in when starters leave the court.
On 2024-25 its log loss is 0.945 against 1.237 for the fill rates alone (−0.292, 90% interval −0.303 to −0.280). `entries` holds
its chances before each team's next game, and `history_replacements` and `history_own` its scores before every played game.
The every-change law (`change.py`, `2026-12-29_change_net` with networks, in service since 30 December 2026) covers every change, with game state,
fouls, the score, pairs who come in together and a starter's own weights (`docs/single_entry_law_plan.md`); builds carry its scores.

## Known gaps

- It cannot see why a coach changes a five while everyone is available: it is better there than before (1.83 against 1.95), but
  the loss is still 1.83, against 0.16 when the five stays.
- The pair inputs describe habit, not intent: two players may have been kept apart by an injury or a trade and not by design.
- The hub has no coach of a past game, so the chart cannot learn a coach's habits. A team's own habits, tried in their place on
  22 December 2026, did not help.
- A player who changes teams stays on the old team's list until the new team lists them for a game.
- Availability is what the box score and the inactive list say afterwards. The charts fitted before 21 December 2026 count a DNP for an
  injury as available. Tonight's availability is the reader's to supply.
- Fitted and scored on the regular season, from 2018-19; past states of 2024-25 also cover its play-in and playoffs. 2025-26 on is not scored.

## Documents

- `docs/depth_chart.pdf` (source `.tex`): the specification: the replacement graph, the law of the starting five, its likelihood and fit,
  three teams' charts, the entry law, the weights, results and limits.
- `docs/production_model.md`: the chart in service. It gives every learned number to the last digit, the fixed numbers, how the
  chart was trained, and its scores. It is written by `scripts/describe.py`, and again by `scripts/promote.py` at each promotion.
- `docs/method.md`: how the inputs were chosen, what did not help, and how much each chart gained.
- `docs/theory/depth_chart_theory.pdf` (source `.tex`): the theory behind the model, what the chart uses of it and what it does not, and the
  test of the inputs it suggested, which entered the chart on 20 December 2026.
- `experiments/`: the scripts behind the documents' results: that test, the chart of recent play, the correction of who could play and
  the search of 22 December. The package, the tests and the nightly update do not use them; `experiments/README.md` says which
  code each runs against.
- `docs/archive/`: the document of the chart when it was part of the rotation model.
- `spoke.toml`: how to set up, test and run this spoke; what it reads and writes.
- `CLAUDE.md`: working rules for sessions. The spoke standard: `~/Dropbox/portal_pivot_db/docs/SPOKES.md`.

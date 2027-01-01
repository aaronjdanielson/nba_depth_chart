# Experiments

The scripts behind the results the documents report, kept so that each can be run again. They are records, not part of the spoke:
the package (`nba_depth_chart/`), the tests and the nightly update do not import or run them, none of them builds a document, and
none fitted the chart in service. `scripts/fit.py` did, as `docs/depth_chart.pdf` ("Fitting") and `docs/production_model.md` describe.

Each set was written for the package as it stood when it ran. A script's first lines say what it computes and how to call it. The
scripts read the hub read-only, through the package. Those that write (openings, fits, logs) write to the folder `DEPTH_CHART_SCRATCH`
names; the theory's test falls back to the system's temporary folder. `score_versions.py`, `first_game_back_2025.py`, `availability.py`,
`three_charts.py` and `entry_law.py` write nothing.

| scripts | the result behind | package to run against |
|---|---|---|
| `forms.py`, `pair_terms.py`, `pair_terms2.py` | the test of the theory's inputs (`docs/theory/depth_chart_theory.pdf`, Section 9), which chose the chart of 20 December 2026 | commit 7581c43 |
| `recent_play_build.py`, `recent_play_select.py`, `recent_play_returns.py`, `recent_play_rounds.sh` | the chart of recent play (`docs/method.md`, "The chart of recent play") | commit f95b05a |
| `score_versions.py`, `first_game_back_2025.py` | the stored charts scored on 2024-25 (`docs/method.md`, "Confirmation on 2024-25", and the specification) | this repository's |
| `availability.py` | who could play, corrected (`docs/method.md`, "Who was available (21 December 2026)") | this repository's |
| `three_charts.py` | the three teams' charts of `docs/depth_chart.pdf` ("Three depth charts"), by the chart of 22 December on the games before that day | this repository's |
| `avenues/`, run in order by `avenues/rounds.sh` | the search that chose the chart in service (`docs/method.md`, "Every remaining avenue (22 December 2026)") | commit 539151c with `package_21_december.patch` |
| `entry_law.py` | the entry law's forms on 2023-24 and the check against ESPN's charts (`docs/method.md`, "Who comes in during a game"); `scripts/fit_entry.py` confirmed and stored it | this repository's |
| `settled_five.py`, `standing.py` | a player's standing in place of the last game (`docs/method.md`, "A player's standing, given who is available") | commit 4193759 or later |
| `score_all_versions.py` | every stored chart on 2024-25, who could play corrected (`docs/method.md`, "How much better, 19 to 23 December 2026") | this repository's |
| `stacking.py`, `context.py`, `clock.py`, `roles.py`, `drift.py` | ideas 2 to 6 of `docs/literature_ideas.md`: blending charts, context from the other available players, a player's clock, the five's roles, a drifting standing; none kept | this repository's |
| `neural_energy.py` | idea 7: a learned energy beside the linear one; its form N2 is the chart in service (`2026-12-28_pair_net`, fitted by `scripts/fit.py`) | this repository's |
| `neural_change.py` | idea 8: the networks of the every-change law in service (`2026-12-29_change_net`, fitted by `scripts/fit_change.py --net`) | this repository's |
| `boosted_pairs.py` | ideas 9 and 9b: boosted trees as the pair energy, alone and beside N2; not kept | this repository's |
| `seed_ensemble.py` | idea 10: five N2 fits averaged; stored as `2026-12-30_ensemble` (fitted by `scripts/fit.py --form ensemble`) | this repository's |
| `set_attention.py` | idea 11: the other available players read by pooling or attention; not kept | this repository's |
| `sequence_encoder.py`, `sequence_ensemble.py` | ideas 12 and 12b: a player's last ten games through a window (kept on 2023-24 and 2024-25), and five such fits averaged; stored as `2027-01-01_window_ensemble` (fitted by `scripts/fit.py --form window_ensemble`) | this repository's |

## With this repository's package

`score_versions.py`, `first_game_back_2025.py`, `availability.py`, `three_charts.py`, `entry_law.py`, `settled_five.py`, `standing.py` and
`score_all_versions.py` import the package beside them and read the stored charts in `artifacts/chart`, which is kept outside git.
`standing.py` takes about 40 minutes and 4.5 GB, `settled_five.py` about 17 minutes; the others a minute or two. From the repository's top folder, for example:

    .venv/bin/python experiments/score_versions.py 2026-12-19_replacement 2026-12-20_depth_edge 2026-12-20_recent_play
    .venv/bin/python experiments/availability.py select recent_play

## The ideas from the literature (25 December 2026 on)

The scripts of ideas 2 to 12b each carry a rule written in `docs/literature_ideas.md` before anything was scored: the form is chosen on
2023-24 from fits to 2018-19 to 2022-23, and only the chosen form is scored on 2024-25. Three things to know before running one:

- **They build on each other's files** in `DEPTH_CHART_SCRATCH`. `neural_energy.py walk` and `m0` write the openings and the linear fits
  (`neural/`) that every later idea starts from; `context.py` reads idea 2's `stacking_members.pkl` for its comparison with the linear chart;
  ideas 10, 11, 12 and 12b start from idea 7's N2 fits, and 12b from idea 10's and 12's members.
- **Keep `DEPTH_CHART_SCRATCH` in a folder that survives a restart**, for example `~/.cache/nba_depth_chart/experiments`. On 31 December 2026
  a cleanup and then a restart emptied the system's temporary folder, and with it every fitted member of ideas 7, 10 and 12.
- **PyTorch** is needed by `neural_change.py`, `set_attention.py`, `sequence_encoder.py` and `sequence_ensemble.py` only. It is installed in
  `.venv` by hand (2.16) and is in no requirements file: the package, the tests and the nightly update do not use it.

A chart fit takes 25 to 70 minutes and 2 GB on one thread; run two at a time at most while other models are fitting.

## With an earlier package

Export the package of the commit into a folder of your own and point the scripts at it. Give absolute paths: the shell scripts change
to their own folder. From the repository's top folder:

    git archive f95b05a nba_depth_chart | tar -x -C <folder>        # 7581c43 for the theory's test
    export DEPTH_CHART_REPO=<folder> DEPTH_CHART_SCRATCH=<folder for the openings and fits> PYTHON=$PWD/.venv/bin/python
    $PYTHON experiments/recent_play_build.py && bash experiments/recent_play_rounds.sh

The search of 22 December ran against a package that no commit holds: commit 539151c with the availability rule of 21 December 2026
added, before any input it tested entered the package. `package_21_december.patch` turns an export of 539151c into it:

    git archive 539151c nba_depth_chart | tar -x -C <folder>
    patch -p1 -d <folder> < experiments/package_21_december.patch
    export DEPTH_CHART_REPO=<folder> DEPTH_CHART_SCRATCH=<folder for the openings and fits> PYTHON=$PWD/.venv/bin/python
    bash experiments/avenues/rounds.sh

Each fit needs 2 to 3 GB; both shell scripts run up to five at a time, of two threads each.

## Checked

Until 22 December 2026 these scripts were in `docs/theory/experiments/`. After the move, that day:

- The patch, applied to an export of 539151c, gives file for file the package the search ran against.
- `avenues/base.py`, run against that package, wrote the search's 14,117 openings and its base value for value, and scored 0.9487 on
  2023-24.
- `availability.py select recent_play` gave 1.0708, 0.9675 and 0.9487 on 2023-24, the figures of `docs/method.md`. Its forms are now
  named input by input, so a package with later inputs fits them as the package of 21 December did: its refit ended at the penalised
  loss of `avenues/base.py`'s fit, 1.0715001469028236, in every digit.
- `score_versions.py` gave the 2024-25 figures of the documents for the charts of 19 and 20 December and of recent play.
- The scripts of the theory's test and of recent play import against exports of 7581c43 and f95b05a. They find the package through
  `DEPTH_CHART_REPO`, and each other in the folder they share, so the move left them as they were.

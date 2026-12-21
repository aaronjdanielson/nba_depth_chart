#!/bin/bash
# The three rounds behind the chart of recent play (docs/method.md), on the selection split: fit to 2018-19 .. 2022-23, score 2023-24.
#
# Kept as the record. It is not part of the spoke: the package does not use it and the nightly update does not run it. It was written for
# the package as it stood at commit f95b05a, before the chosen inputs entered it, so run it against an export of that commit:
#
#     git archive f95b05a nba_depth_chart | tar -x -C <folder>
#     export DEPTH_CHART_REPO=<folder> DEPTH_CHART_SCRATCH=<folder for the openings and fits>
#     python recent_play_build.py && bash recent_play_rounds.sh
#
# Each round runs its fits as five processes of two threads each; PYTHON names the interpreter (default: python).
cd "$(dirname "$0")" || exit 1
: "${DEPTH_CHART_REPO:?}" "${DEPTH_CHART_SCRATCH:?}"
PY=${PYTHON:-python}
OUT=$DEPTH_CHART_SCRATCH
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 MKL_NUM_THREADS=2

# Round 1: each block alone beside the chart of 20 December, and all together.
ALL=behind_sum+behind_log+behind_any+back0+back1_bench+back2_bench+back_bench_minutes+give_back+gs36_long+gs36_short+pm48_long+pm48_short+close_rel+strong_slope+strong_x_tonight
$PY recent_play_select.py fit base behind_sum behind_log > "$OUT/r1_p1.log" 2>&1 &
$PY recent_play_select.py fit behind_any back1_bench+back2_bench back1_bench+back2_bench+give_back > "$OUT/r1_p2.log" 2>&1 &
$PY recent_play_select.py fit back0+back1_bench+back2_bench+back_bench_minutes+give_back gs36_long+gs36_short pm48_long+pm48_short > "$OUT/r1_p3.log" 2>&1 &
$PY recent_play_select.py fit gs36_long+gs36_short+pm48_long+pm48_short close_rel > "$OUT/r1_p4.log" 2>&1 &
$PY recent_play_select.py fit strong_slope+strong_x_tonight $ALL > "$OUT/r1_p5.log" 2>&1 &
wait
$PY recent_play_select.py summary > "$OUT/r1_summary.log" 2>&1

# Round 2: recent play on a scale near one; every other block beside recent play; recent play split by whether the player started the last game.
PLAY=gs_long+gs_short+pm_long+pm_short
BACK5=back0+back1_bench+back2_bench+back_bench_minutes+give_back
BACK3=back0+back_bench_minutes+give_back
SPLIT=gs_long+pm_long+gs_short_bench+gs_short_start+pm_short_bench+pm_short_start
ALL=behind_any+$BACK5+$PLAY+close_rel+strong_slope10+strong_x10
$PY recent_play_select.py fit $PLAY $PLAY+behind_any > "$OUT/r2_p1.log" 2>&1 &
$PY recent_play_select.py fit back0 $PLAY+$BACK5 > "$OUT/r2_p2.log" 2>&1 &
$PY recent_play_select.py fit $BACK3 $PLAY+$BACK3 > "$OUT/r2_p3.log" 2>&1 &
$PY recent_play_select.py fit $PLAY+close_rel $PLAY+strong_slope10+strong_x10 > "$OUT/r2_p4.log" 2>&1 &
$PY recent_play_select.py fit $SPLIT $ALL > "$OUT/r2_p5.log" 2>&1 &
wait
$PY recent_play_select.py summary $PLAY $PLAY $PLAY+behind_any $PLAY+$BACK5 $PLAY+$BACK3 $PLAY+close_rel $PLAY+strong_slope10+strong_x10 $SPLIT $ALL > "$OUT/r2_vs_play.log" 2>&1
$PY recent_play_select.py summary base base $PLAY back0 $BACK3 $SPLIT $ALL > "$OUT/r2_vs_base.log" 2>&1

# Round 3: the candidate form (recent play, first game back, behind the missing) and what may still add to it.
FORM=$PLAY+back0+behind_any
$PY recent_play_select.py fit $PLAY+back0 $FORM > "$OUT/r3_p1.log" 2>&1 &
$PY recent_play_select.py fit $PLAY+back0+back_bench_minutes+give_back+behind_any gs_short+pm_long+pm_short+back0+behind_any > "$OUT/r3_p2.log" 2>&1 &
$PY recent_play_select.py fit $FORM+close_rel+strong_slope10+strong_x10 $FORM+close_rel_bench+close_rel_start > "$OUT/r3_p3.log" 2>&1 &
$PY recent_play_select.py fit $FORM+close_short_bench+close_rel_bench $FORM+strong_x10 > "$OUT/r3_p4.log" 2>&1 &
wait
$PY recent_play_select.py summary base base $PLAY $PLAY+back0 $FORM > "$OUT/r3_vs_base.log" 2>&1
$PY recent_play_select.py summary $FORM $FORM $PLAY+back0 $PLAY+back0+back_bench_minutes+give_back+behind_any gs_short+pm_long+pm_short+back0+behind_any \
    $FORM+close_rel+strong_slope10+strong_x10 $FORM+close_rel_bench+close_rel_start $FORM+close_short_bench+close_rel_bench $FORM+strong_x10 > "$OUT/r3_vs_form.log" 2>&1
$PY recent_play_select.py summary base base gs_short+pm_long+pm_short+back0+behind_any > "$OUT/r3_chosen_vs_base.log" 2>&1
grep -h "converged" "$OUT"/r*_p*.log | grep -c "False" | sed 's/^/fits not converged: /'

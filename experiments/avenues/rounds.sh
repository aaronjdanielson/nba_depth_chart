#!/bin/bash
# The search of 22 December 2026 ("Every remaining avenue" in docs/method.md): the screen, four rounds of forms and the chosen form on the
# selection split (fit to 2018-19 .. 2022-23, score 2023-24), then its one confirmation on 2024-25. The run names are those of the tables'
# rows in the record (F1, Q2, J3, Z3, ...).
#
# Kept as the record. It is not part of the spoke: the package does not use it and the nightly update does not run it. The scripts were
# written for the package as it stood during the search, before any input they test entered it: commit 539151c with the availability rule
# of 21 December 2026 (experiments/package_21_december.patch). Run them against that package, from the repository's top folder:
#
#     git archive 539151c nba_depth_chart | tar -x -C <folder>
#     patch -p1 -d <folder> < experiments/package_21_december.patch
#     export DEPTH_CHART_REPO=<folder> DEPTH_CHART_SCRATCH=<folder for the openings and fits>
#     bash experiments/avenues/rounds.sh
#
# Up to five fits run at a time, of two threads each; each needs 2 to 3 GB. PYTHON names the interpreter (default: python).
#
# Checked on 22 December 2026 against the files of the search itself:
#   - the openings, the base and every extras file come back value for value, and so does the screen's output;
#   - fits made with these scripts come back value for value (round 3, Z2, Z3, and confirm.py's check on 2023-24);
#   - runs first made with earlier versions of the fitter (rounds 1, 2 and 4, Z1) land on the same optimum within the solver's tolerance:
#     the same penalised loss to ten decimals, and mean log losses within 3e-7.
# Every run after Q2 starts from Q2's weights, so a full run carries that tolerance on; the figures of docs/method.md are printed to four
# decimals.
cd "$(dirname "$0")" || exit 1
: "${DEPTH_CHART_REPO:?}" "${DEPTH_CHART_SCRATCH:?}"
PY=${PYTHON:-python}
OUT=$DEPTH_CHART_SCRATCH
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 MKL_NUM_THREADS=2

# fits <jobs> <log> [VAR=value ...] < lines: one fit.py per line (its name, then its inputs), <jobs> at a time
fits() { local jobs=$1 log=$2; shift 2; grep -v '^ *$' | env "$@" xargs -P "$jobs" -L 1 $PY fit.py >> "$OUT/$log.log" 2>> "$OUT/$log.err"; }
# tunes <jobs> <log> FORM=<inputs> BASE=<run> < lines: one tune.py per line (its name, then its settings)
tunes() { local jobs=$1 log=$2; shift 2; grep -v '^ *$' | env "$@" xargs -P "$jobs" -L 1 $PY tune.py >> "$OUT/$log.log" 2>> "$OUT/$log.err"; }

# The base; the screen (each signal beside the base, whose weights are held fixed); the inputs.
$PY base.py > "$OUT/base.log" 2>&1 || exit 1
for g in five halves team; do $PY signals.py $g > "$OUT/screen_$g.log" 2>&1 & done; wait
for g in report other joint; do $PY signals.py $g > "$OUT/screen_$g.log" 2>&1 & done; wait
$PY extras.py > "$OUT/extras.log" 2>&1 || exit 1
$PY lastmin.py > "$OUT/lastmin.log" 2>&1 &
$PY last_play.py > "$OUT/last_play.log" 2>&1 &
$PY habits.py > "$OUT/habits.log" 2>&1 &
$PY makeup_habits.py > "$OUT/makeup_habits.log" 2>&1; wait
$PY pair_starts.py > "$OUT/pair_starts.log" 2>&1                     # adds to extras_d.pkl

# Round 1: the last game, every weight fitted from zero. F0 is the base fitted the same way.
LAST="promoted_half pulled_half minutes_starter minutes_reserve margin_starter streak_starter start_run height makeup"
fits 5 round1 <<EOF
F0
F1 promoted_half pulled_half
F2 minutes_starter minutes_reserve
F3 margin_starter
F4 streak_starter
F5 start_run
F6 height
F7 makeup
F8 $LAST
F9 $LAST memory
F10 $LAST closer_starter closer_reserve
D1 minutes_starter minutes_reserve margin_starter streak_starter start_run height makeup
D2 promoted_half pulled_half margin_starter streak_starter start_run height makeup
D3 promoted_half pulled_half minutes_starter minutes_reserve streak_starter start_run height makeup
D4 promoted_half pulled_half minutes_starter minutes_reserve margin_starter start_run height makeup
D5 promoted_half pulled_half minutes_starter minutes_reserve margin_starter streak_starter height makeup
D6 promoted_half pulled_half minutes_starter minutes_reserve margin_starter streak_starter start_run makeup
D7 promoted_half pulled_half minutes_starter minutes_reserve margin_starter streak_starter start_run height
EOF
P1="promoted_half pulled_half minutes_starter minutes_reserve margin_starter start_run height"
fits 5 round1 <<EOF
P1 $P1
P2 $P1 memory
P4 $P1 promoted_half_open minutes_reserve_open
N1 $P1 start_long_sq start_short_sq minutes_long_sq minutes_short_sq
N2 $P1 prev_x_start_short prev_x_minutes_short prev_x_start_long prev_x_local_rate
N3 $P1 returning_x_start_long returning_x_minutes_short new_team_x_minutes_long
N4 $P1 start_long_h-2 start_long_h0 start_long_h2 minutes_long_h0.25 minutes_long_h0.5
EOF

# Round 2: shapes of the chart's own inputs, from zero.
Q2="$P1 memory returning_x_start_long returning_x_minutes_short new_team_x_minutes_long start_long_h-2 start_long_h0 start_long_h2 minutes_long_h0.25 minutes_long_h0.5"
SHORT="start_short_h0.3 start_short_h0.7 minutes_short_h0.25 minutes_short_h0.5 local_rate_h0.3 local_rate_h0.7"
MORE="returning_x_start_short returning_x_local_rate returning_x_minutes_long new_team_x_start_long new_team_x_minutes_short new_team_x_start_short"
fits 4 round2 MAXITER=3000 <<EOF
Q1 $P1 memory returning_x_start_long returning_x_minutes_short new_team_x_minutes_long
Q2 $Q2
Q3 $Q2 $SHORT
Q4 $Q2 $MORE
EOF
fits 2 round2 MAXITER=4000 <<EOF
Q5 $Q2 $SHORT $MORE
Q6 $Q2 minutes_short_h0.25 local_rate_h0.3 local_rate_h0.7 returning_x_start_short new_team_x_minutes_short
EOF

# Round 3: everything else, beside Q2 and from its weights.
COMP="comp_g3_b1 comp_g2_b2 comp_g3_b2 comp_g4_b1 comp_g2_b0 comp_g3_b0 comp_g1_b1 comp_g1_b2 comp_g4_b0 comp_g2_b3 comp_rare"
fits 2 round3 WARM=Q2 MAXITER=4000 <<EOF
K0 $Q2
K1 $Q2 kept_pairs
K2 $Q2 keep_all
K3 $Q2 changes_2plus
K4 $Q2 kept_pairs kept_pairs_missing
EOF
fits 1 round3 WARM=Q2 MAXITER=4000 DECAY=0.8 <<< "W1 $Q2" &
fits 1 round3 WARM=Q2 MAXITER=4000 DECAY=0.6 <<< "W2 $Q2" &
fits 1 round3 WARM=Q2 MAXITER=4000 RIDGE=3 <<< "R1 $Q2" &
fits 1 round3 WARM=Q2 MAXITER=4000 RIDGE=30 <<< "R2 $Q2"; wait
fits 1 round3 WARM=Q2 SAVE_LP=1 <<< "Q2lp $Q2"                            # every five's log chance, for changes.py and enters.py
fits 3 round3 WARM=Q2 MAXITER=4000 EXTRAS="$OUT/extras_b.pkl" <<EOF
L1 $Q2 gs_last_starter gs_last_reserve
L2 $Q2 pm_last_starter pm_last_reserve
L3 $Q2 gs_last_starter gs_last_reserve pm_last_starter pm_last_reserve
EOF
fits 2 round3 WARM=Q2 MAXITER=4000 EXTRAS="$OUT/extras_c.pkl" <<EOF
H1 $Q2 fr_habit deep_habit rank_habit
H2 $Q2 tight_x_minutes tight_x_start tight_x_prev
H3 $Q2 stint_x_minutes stint_x_prev share_x_prev
H4 $Q2 fr_habit deep_habit rank_habit tight_x_minutes tight_x_start tight_x_prev stint_x_minutes stint_x_prev share_x_prev
EOF
fits 2 round3 WARM=Q2 MAXITER=4000 EXTRAS="$OUT/extras_d.pkl" <<EOF
C1 $Q2 $COMP
C2 $Q2 guard_habit big_habit
C3 $Q2 guard_habit big_habit $COMP
EOF
fits 2 round3 WARM=Q2 MAXITER=4000 EXTRAS="$OUT/extras_e.pkl" <<EOF
M1 ${Q2/ memory/} pair_starts
M2 $Q2 pair_starts
EOF

# Round 4: the fixed numbers, each alone and then together, with Q2's inputs refitted from Q2's weights.
J3="tau_short=2 near_step=0.2 apart_s=150 slow=0.93 back_games=3 prior_games_player=1 prior_games=0.5 context_fade=0.95"
tunes 3 round4 FORM="$Q2" BASE=Q2 <<EOF
T0
Ta0 tau_short=2
Ta1 tau_short=3
Ta2 tau_short=8
Tb1 tau_long=15
Tb2 tau_long=40
Tc0 prior_games_player=0.5
Tc1 prior_games_player=1
Tc2 prior_games_player=8
Td0 slow=0.93
Td1 slow=0.95
Td2 slow=0.985
Te1 fast=0.85
Te2 fast=0.94
Tf1 pair_season=0.25
Tf2 pair_season=0.8
Tg0 near_step=0.2
Tg1 near_step=0.4
Tg2 near_step=1.2
Th1 game_score_minutes=25
Th2 game_score_minutes=150
Ti1 plus_minus_minutes=120
Ti2 plus_minus_minutes=750
Tj1 prior_openings=1
Tj2 prior_openings=8
Tk0 prior_games=0.5
Tk1 prior_games=1
Tk2 prior_games=8
Tl0 apart_s=150
Tl1 apart_s=300
Tl2 apart_s=1200
Tm1 core=6
Tm2 core=10
Tn1 context_fade=0.95
Tn2 context_fade=1.0
To1 context_prior=0.3
To2 context_prior=3
Tp0 back_games=3
Tp1 back_games=5
Tp2 back_games=20
Tq1 back_prior=0.3
Tq2 back_prior=3
J1 tau_short=3 near_step=0.4 apart_s=300 slow=0.95 back_games=5 prior_games_player=1 prior_games=1 context_fade=0.95
J2 tau_short=2 near_step=0.4 apart_s=150 slow=0.95 back_games=3 prior_games_player=1 prior_games=0.5 context_fade=0.95
J3 $J3
J4 tau_short=1.5 near_step=0.1 apart_s=75 slow=0.9 back_games=2 prior_games_player=1 prior_games=0.25 context_fade=0.95
J5 tau_short=1.5 near_step=0.2 apart_s=150 slow=0.93 back_games=3 prior_games_player=1 prior_games=0.5 context_fade=0.95
EOF

# The chosen form, Z3: Q2's inputs and the make-up classes, with J3's numbers. Beside it the shapes of Q5 with J3's numbers (Z1), and both (Z2).
tunes 1 final FORM="$Q2 $SHORT $MORE" BASE=Q5 <<< "Z1 $J3" &
tunes 1 final FORM="$Q2 $COMP" BASE=J3 <<< "Z3 $J3"; wait
tunes 1 final FORM="$Q2 $SHORT $MORE $COMP" BASE=Z1 <<< "Z2 $J3"

# Where the loss lies, and the tables of docs/method.md.
{ $PY changes.py; $PY changes.py "$OUT/Q2lp_lp.pkl"; $PY enters.py "$OUT/Q2lp_lp.pkl"; $PY where.py Q2 Z3; } > "$OUT/diagnostics.log" 2>&1
T="Ta0 Ta1 Ta2 Tb1 Tb2 Tc0 Tc1 Tc2 Td0 Td1 Td2 Te1 Te2 Tf1 Tf2 Tg0 Tg1 Tg2 Th1 Th2 Ti1 Ti2 Tj1 Tj2 Tk0 Tk1 Tk2 Tl0 Tl1 Tl2 Tm1 Tm2 Tn1 Tn2 To1 To2 Tp0 Tp1 Tp2 Tq1 Tq2"
{
    $PY compare.py F1 F2 F3 F4 F5 F6 F7 F8 F9 F10 P1 P2 P4 Q2 J3 C1 Z1 Z2 Z3
    $PY compare.py --base F8 D1 D2 D3 D4 D5 D6 D7
    $PY compare.py --base P1 P2 P4 N1 N2 N3 N4
    $PY compare.py --base P2 Q1 Q2 Q3 Q4 Q5 Q6
    $PY compare.py --base Q2 K0 K1 K2 K3 K4 L1 L2 L3 W1 W2 R1 R2 H1 H2 H3 H4 C1 C2 C3 M1 M2 T0 $T J1 J2 J3 Z3
    $PY compare.py --base C1 C3
    $PY compare.py --base J3 J4 J5 Z1 Z3
    $PY compare.py --base Z3 Z1 Z2
} > "$OUT/summary.log" 2>&1

# The one score of 2024-25. First confirm.py must give Z3 on 2023-24 (one step from its weights); then the form is fitted to 2018-19 ..
# 2023-24 and scored on 2024-25, beside the chart of recent play fitted the same way.
FORM="$Q2 $COMP" BASE=Z3 $PY confirm.py form 2024-07-01 2023 2024 $J3 > "$OUT/confirm_check.log" 2>&1
$PY confirm.py base 2025-07-01 2024 2025 > "$OUT/confirm_base_2025.log" 2>&1 &
FORM="$Q2 $COMP" BASE=Z3 $PY confirm.py form 2025-07-01 2024 2025 $J3 > "$OUT/confirm_form_2025.log" 2>&1; wait
$PY confirm_compare.py 2025 > "$OUT/confirm_2025.log" 2>&1
grep -h "converged False" "$OUT"/*.log | cut -c1-60 | sed 's/^/not converged: /'

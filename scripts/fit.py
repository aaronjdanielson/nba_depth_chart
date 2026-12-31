#!/usr/bin/env python3
"""Fit the chart and store it as a new version: python scripts/fit.py <version> [--form last_game|pair_net|ensemble|recent_play|depth_edge|plain] [--plain]

Fitted to every season to 2023-24 and scored on 2024-25, in two halves: before 1 February (used to choose) and after. Later
seasons are not read. The forms:

    last_game    every input of this code, with the numbers chosen on 22 December 2026 (LAST_GAME): the form chosen in the
                 search of that day (docs/method.md, "Every remaining avenue") (the default)
    pair_net     last_game, then a player network and a pair network fitted beside it (nba_depth_chart/net.py), with its
                 linear weights refitted: the form chosen and confirmed on 28 December 2026 (docs/literature_ideas.md, idea 7). The
                 networks' fit stops at net.STEPS steps, as chosen; it is stored though it has not converged there
    ensemble     pair_net fitted five times from the same last_game, the networks drawn with seeds 0 to 4 (seed 0 is pair_net),
                 the chances averaged: the form chosen and confirmed on 30 December 2026 (docs/literature_ideas.md, idea 10, EP).
                 The members are fitted --workers at a time (default 2), each in its own process
    recent_play  without the team's last game, the shapes of the clock's inputs and the terms of the whole five, with the numbers
                 of replacement.CONSTANTS: the form fitted on 20 and 21 December 2026
    depth_edge   without recent play, a starter's first game back and the depth behind the missing as well: the form of the
                 chart in service from 20 December 2026
    plain        without recent minutes, recent play, the replacement history, the earlier games like tonight's, a starter's first
                 game back and the pair's own history: the chart of the rotation model of December 2026 (--plain is the same)

A chart is saved with its form's inputs and numbers only, so its tables have the columns of that form. Every form but the plain
counts out a player the box score marks DNP for a reason other than the coach's decision (games.rosters); the plain keeps the
rotation model's rule, which counts them available. A version is never overwritten; scripts/promote.py puts one in service."""
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nba_depth_chart import chart as C, net, provenance  # noqa: E402
from nba_depth_chart.build import Inputs, version_dir  # noqa: E402
from nba_depth_chart.replacement import CONSTANTS, VACANCY  # noqa: E402

LAST_FIT, SCORED, BEFORE, HALF = 2024, 2025, "2025-07-01", pd.Timestamp("2025-02-01")
# The numbers chosen on 22 December 2026 (round 4 of the search, J3): shorter clocks, a weaker pull toward the league, closeness
# that falls more slowly with position, less time added to a pair's, faster fading pair counts, a shorter memory before an absence,
# less prior weight in the starts gained, faster fading like games.
LAST_GAME = {**CONSTANTS, "clock_games": [2.0, 25.0], "play_games": [2.0, 25.0], "clock_prior_games": 1.0, "near_step": 0.2, "apart_seconds": 150.0,
             "pair_fade": [0.93, 0.90], "back_games": 3, "prior_games": 0.5, "context_fade": 0.95}
# form: (the inputs chart.fit uses, the numbers of priority, vacancy, pair and five inputs saved, dnp_reason_out, the numbers, the
# solver's most steps: from zero the form of 22 December takes more than SOLVER_OPTIONS allows)
FORMS = {"last_game": (dict(), (len(C.PRIORITY), len(VACANCY), len(C.PAIR), len(C.FIVE)), True, LAST_GAME, 20000),
         "pair_net": (dict(), (len(C.PRIORITY), len(VACANCY), len(C.PAIR), len(C.FIVE)), True, LAST_GAME, 20000),
         "ensemble": (dict(), (len(C.PRIORITY), len(VACANCY), len(C.PAIR), len(C.FIVE)), True, LAST_GAME, 20000),
         "recent_play": (dict(priority=C.CLOCK + C.PLAY, five=[]), (len(C.CLOCK + C.PLAY), len(VACANCY), len(C.PAIR), 0), True, CONSTANTS, None),
         "depth_edge": (dict(priority=C.CLOCK, vacancy=VACANCY[:6], five=[]), (len(C.CLOCK), 6, len(C.PAIR), 0), True, CONSTANTS, None),
         "plain": (dict(vacancy=[], pair=[], five=[], priority=[p for p in C.CLOCK if p != "minutes_short_48"]), (len(C.CLOCK), 5, len(C.PAIR_ROLES), 0), False,
                   CONSTANTS, None)}


def scores(chart, ops) -> dict:
    s = C.score(chart, ops); prev = [o.feats[:, C._F["prev_started"]] for o in ops]; late = np.array([o.date >= HALF for o in ops])
    missing = np.array([p.sum() < 5 for p in prev]); same = np.array([(p == o.started).all() for p, o in zip(prev, ops)]); out = {}
    for half, h in (("to 31 January", ~late), ("from 1 February", late), ("season", late | True)):
        for name, g in (("all", missing | True), ("a starter of the last game missing", missing), ("all five there, five changed", ~missing & ~same), ("all five there, unchanged", ~missing & same)):
            k = h & g; out[f"2024-25 {half}: {name}"] = dict(n=int(k.sum()), log_loss=round(float(s["loss"][k].mean()), 4), five_right=round(float(s["exact"][k].mean()), 4), starters_right=round(float(s["hit"][k].mean()), 4))
    return out


def form_chart(fitted: C.Chart, sizes: tuple[int, int, int, int], rule: bool) -> C.Chart:
    """The fitted weights cut to the form's inputs: those left out of the fit are exactly zero."""
    p, v, q, f = sizes
    if any(w[n:].any() for w, n in ((fitted.priority, p), (fitted.vacancy, v), (fitted.pair, q), (fitted.five, f))):
        raise ValueError("an input outside the form carries weight")
    return C.Chart(fitted.priority[:p], fitted.vacancy[:v], fitted.opponent, fitted.pair[:q], fitted.opponent_mean, fitted.report, rule, fitted.five[:f],
                   fitted.constants)


SEEDS = [0, 1, 2, 3, 4]                     # the ensemble's members: the seeds their networks are drawn with
_WORK: dict = {}


def _start_worker(ops, chart) -> None:
    _WORK.update(ops=ops, chart=chart)


def _member(seed: int) -> C.Chart:
    return net.fit(_WORK["ops"], _WORK["chart"], seed=seed)


def ensemble(fitted, chart: C.Chart, workers: int) -> C.Chart:
    """pair_net fitted once for each of SEEDS from ``chart``, as members of one chart that averages their chances."""
    with ProcessPoolExecutor(workers, initializer=_start_worker, initargs=(fitted, chart)) as pool:
        members = list(pool.map(_member, SEEDS))
    report = dict(n_openings=len(fitted), average="chances", seeds=SEEDS, start=dict(chart.report),
                  members=[dict(seed=s, converged=m.report["converged"], steps=m.report["steps"], mean_loss=m.report["mean_loss"]) for s, m in zip(SEEDS, members)])
    m = members[0]
    return C.Chart(m.priority, m.vacancy, m.opponent, m.pair, m.opponent_mean, report, m.dnp_reason_out, m.five, dict(m.constants), m.net, members)


def main() -> int:
    a = argparse.ArgumentParser(description=__doc__.split("\n")[0]); a.add_argument("version"); a.add_argument("--form", choices=list(FORMS), default="last_game")
    a.add_argument("--plain", action="store_true", help="the same as --form plain")
    a.add_argument("--workers", type=int, default=2, help="ensemble members fitted at once"); a = a.parse_args(); to = version_dir(a.version)
    form = "plain" if a.plain else a.form; use, sizes, rule, numbers, steps = FORMS[form]
    if to.exists():
        print(f"{to} exists; a version is never overwritten"); return 1
    inputs = Inputs.read(BEFORE); rows, _ = inputs.walk(rule, numbers); ops = C.openings(rows, numbers)
    fitted = [o for o in ops if o.season <= LAST_FIT]; chart = form_chart(C.fit(fitted, constants=numbers, maxiter=steps, **use), sizes, rule)
    if not chart.report["converged"]:
        print("the fit did not converge", chart.report); return 1
    if form == "pair_net":
        chart = net.fit(fitted, chart)
    elif form == "ensemble":
        chart = ensemble(fitted, chart, a.workers)
    sc = scores(chart, [o for o in ops if o.season == SCORED])
    to.mkdir(parents=True); chart.save(to / "chart.json")
    provenance.write(to, spoke="nba_depth_chart", output="chart", version=a.version, inputs=inputs.described(), scores=sc,
                     settings=dict(fitted_to="2018-19 to 2023-24", ridge=C.RIDGE, form=form, plain=form == "plain", dnp_reason_out=rule, **chart.report,
                                   **({} if chart.net is None else dict(net=dict(player_hidden=net.PLAYER_HIDDEN, pair_hidden=net.PAIR_HIDDEN, steps=net.STEPS, penalty=net.PENALTY)))))
    for k, v in sc.items():
        print(f"{k:68s} {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

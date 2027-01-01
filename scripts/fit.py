#!/usr/bin/env python3
"""Fit the chart and store it as a new version: python scripts/fit.py <version> [--form last_game|pair_net|ensemble|window_ensemble|recent_play|depth_edge|plain] [--plain]

Fitted to every season to 2023-24 and scored on 2024-25: the season, and its two halves (to 31 January, from 1 February). The first
chart (19 December 2026) was chosen on the first half. Every form since was chosen on 2023-24, fitted to 2022-23; 2024-25 only confirms
it (CLAUDE.md). Later seasons are not read. The forms:

    last_game    every input of this code, with the numbers chosen on 22 December 2026 (LAST_GAME): the form chosen in the
                 search of that day (docs/method.md, "Every remaining avenue") (the default)
    pair_net     last_game, then a player network and a pair network fitted beside it (nba_depth_chart/net.py), with its
                 linear weights refitted: the form chosen and confirmed on 28 December 2026 (docs/literature_ideas.md, idea 7). The
                 networks' fit stops at net.STEPS steps, as chosen; it is stored though it has not converged there
    ensemble     pair_net fitted five times from the same last_game, the networks drawn with seeds 0 to 4 (seed 0 is pair_net),
                 the chances averaged: the form chosen and confirmed on 30 December 2026 (docs/literature_ideas.md, idea 10, EP).
                 The members are fitted --workers at a time (default 2), each in its own process
    window_ensemble
                 ensemble, then each member fitted onward with a window of each player's part in the team's last ten games
                 beside its pair network (net.fit_window), the window's first weights drawn with the member's seed, and the chances
                 averaged: the form chosen and confirmed on 1 January 2027 (docs/literature_ideas.md, ideas 12 and 12b, WE). With
                 --start <version>, the members of that stored ensemble are the starting fits in place of new ones: it must have been
                 fitted with the same numbers to the hub's tables as they are now (its provenance's hashes). A member's fit stops
                 at net.STEPS steps, as chosen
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
import json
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
         "window_ensemble": (dict(), (len(C.PRIORITY), len(VACANCY), len(C.PAIR), len(C.FIVE)), True, LAST_GAME, 20000),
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


def _window_member(q: int) -> C.Chart:
    return net.fit_window(_WORK["ops"], _WORK["chart"].members[q], seed=SEEDS[q])


def window_ensemble(fitted, start: C.Chart, workers: int) -> C.Chart:
    """Each member of the ensemble ``start`` fitted onward with a window (``net.fit_window``), its seed the member's own, as members
    of one chart that averages their chances."""
    with ProcessPoolExecutor(workers, initializer=_start_worker, initargs=(fitted, start)) as pool:
        members = list(pool.map(_window_member, range(len(SEEDS))))
    report = dict(n_openings=len(fitted), average="chances", seeds=SEEDS, window=True, start=dict(start.report),
                  members=[dict(seed=s, converged=m.report["converged"], steps=m.report["steps"], mean_loss=m.report["mean_loss"], message=m.report["message"]) for s, m in zip(SEEDS, members)])
    m = members[0]
    return C.Chart(m.priority, m.vacancy, m.opponent, m.pair, m.opponent_mean, report, m.dnp_reason_out, m.five, dict(m.constants), m.net, members)


def stored_start(version: str, fitted, numbers: dict, rule: bool, described: list[dict]) -> C.Chart:
    """The stored ensemble ``version`` as the start of the window fits: refused unless it is an ensemble of SEEDS without a window,
    fitted with the same numbers and rule of who is available to the hub's tables as they are now (``described``: every input its
    provenance names must have today's hash, so a table the hub has since corrected is seen)."""
    c = C.Chart.load(version_dir(version) / "chart.json"); r = c.report
    if len(c.members) != len(SEEDS) or c.window or r.get("seeds") != SEEDS or r.get("n_openings") != len(fitted) or c.constants != numbers or c.dnp_reason_out != rule:
        raise ValueError(f"{version} is not an ensemble of the seeds {SEEDS} fitted to these {len(fitted)} openings with these numbers")
    now = {d["name"]: d["sha256"] for d in described}; then = {d["name"]: d["sha256"] for d in json.loads((version_dir(version) / provenance.FILE).read_text())["inputs"]}
    changed = sorted(n for n in then if now.get(n) != then[n])
    if changed or set(now) - set(then):
        raise ValueError(f"{version} was fitted to other tables than the hub holds now: {changed or sorted(set(now) - set(then))}")
    return c


def main() -> int:
    a = argparse.ArgumentParser(description=__doc__.split("\n")[0]); a.add_argument("version"); a.add_argument("--form", choices=list(FORMS), default="last_game")
    a.add_argument("--plain", action="store_true", help="the same as --form plain")
    a.add_argument("--start", help="window_ensemble: a stored ensemble whose members are the starting fits")
    a.add_argument("--workers", type=int, default=2, help="ensemble members fitted at once"); a = a.parse_args(); to = version_dir(a.version)
    form = "plain" if a.plain else a.form; use, sizes, rule, numbers, steps = FORMS[form]
    if to.exists():
        print(f"{to} exists; a version is never overwritten"); return 1
    if a.start and form != "window_ensemble":
        print("--start is for --form window_ensemble"); return 1
    inputs = Inputs.read(BEFORE); rows, _ = inputs.walk(rule, numbers); ops = C.openings(rows, numbers)
    fitted = [o for o in ops if o.season <= LAST_FIT]
    if a.start:
        chart = window_ensemble(fitted, stored_start(a.start, fitted, numbers, rule, inputs.described()), a.workers)
    else:
        chart = form_chart(C.fit(fitted, constants=numbers, maxiter=steps, **use), sizes, rule)
        if not chart.report["converged"]:
            print("the fit did not converge", chart.report); return 1
    if form == "pair_net":
        chart = net.fit(fitted, chart)
    elif form == "ensemble":
        chart = ensemble(fitted, chart, a.workers)
    elif form == "window_ensemble" and not a.start:
        chart = window_ensemble(fitted, ensemble(fitted, chart, a.workers), a.workers)
    sc = scores(chart, [o for o in ops if o.season == SCORED])
    to.mkdir(parents=True); chart.save(to / "chart.json")
    described = inputs.described() + ([dict(name=f"artifacts/chart/{a.start}/chart.json", sha256=provenance.file_sha256(version_dir(a.start) / "chart.json"))] if a.start else [])
    window = dict(window_hidden=net.WINDOW_HIDDEN, window_penalty=net.WINDOW_PENALTY) if chart.window else {}
    provenance.write(to, spoke="nba_depth_chart", output="chart", version=a.version, inputs=described, scores=sc,
                     settings=dict(fitted_to="2018-19 to 2023-24", ridge=C.RIDGE, form=form, plain=form == "plain", dnp_reason_out=rule, **chart.report,
                                   **({"start_version": a.start} if a.start else {}),
                                   **({} if chart.net is None else dict(net=dict(player_hidden=net.PLAYER_HIDDEN, pair_hidden=net.PAIR_HIDDEN, steps=net.STEPS, penalty=net.PENALTY, **window)))))
    for k, v in sc.items():
        print(f"{k:68s} {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

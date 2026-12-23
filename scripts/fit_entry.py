#!/usr/bin/env python3
"""Fit the entry law and store it as a new version: python scripts/fit_entry.py <version> [--chart <chart version>]

The events are counted by the walk of the chart named (default: the chart in service), with its numbers and its rule of who was
available, so that the law goes with that chart. Fitted twice: to 2018-19 .. 2022-23 and scored on 2023-24, where the form was
chosen; and to 2018-19 .. 2023-24 and scored on 2024-25, the confirmation. The second fit is the one stored. Each score is set
against the counted graph alone (the fill rates shared out over the bench), with a 90% interval for the difference from 2,000
resamples of team-games. Later seasons are not read. A version is never overwritten; scripts/promote.py --entry puts one in
service."""
import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nba_depth_chart import entry as E, provenance  # noqa: E402
from nba_depth_chart.build import Inputs, in_service, version_dir  # noqa: E402
from nba_depth_chart.chart import Chart  # noqa: E402

BEFORE = "2025-07-01"
SPLITS = (("2023-24", 2023, 2024, "2018-19 to 2022-23"), ("2024-25", 2024, 2025, "2018-19 to 2023-24"))   # (scored, last season fitted, season scored, fitted to)


def interval(d: np.ndarray, games: list, n: int = 2000, seed: int = 0) -> list[float]:
    """5% and 95% points of the mean of d over resampled team-games (all of a team-game's events together)."""
    at = {g: q for q, g in enumerate(dict.fromkeys(games))}; g = np.array([at[x] for x in games]); S, N = np.bincount(g, d), np.bincount(g)
    rng = np.random.default_rng(seed); m = [(lambda i: S[i].sum() / N[i].sum())(rng.integers(0, len(S), len(S))) for _ in range(n)]
    return [round(float(np.quantile(m, 0.05)), 4), round(float(np.quantile(m, 0.95)), 4)]


def main() -> int:
    a = argparse.ArgumentParser(description=__doc__.split("\n")[0]); a.add_argument("version"); a.add_argument("--chart", help="the chart whose walk counts the inputs")
    a = a.parse_args(); to = version_dir(a.version, "entry")
    if to.exists():
        print(f"{to} exists; a version is never overwritten"); return 1
    name, chart = (a.chart, Chart.load(version_dir(a.chart) / "chart.json")) if a.chart else in_service()
    inputs = Inputs.read(BEFORE); left_out = Counter(); events = inputs.events(chart.dnp_reason_out, chart.constants, left_out); scores, law = {}, None
    for label, last, season, fitted_to in SPLITS:
        law = E.fit([e for e in events if e.season <= last], constants=chart.constants, dnp_reason_out=chart.dnp_reason_out)
        if not law.report["converged"]:
            print("the fit did not converge", law.report); return 1
        te = [e for e in events if e.season == season]; s, b = E.score(law, te), E.score(E.counted_law(chart.constants), te); d = s["loss"] - b["loss"]
        scores[f"{label}, fitted to {fitted_to}"] = dict(n_events=len(te), log_loss=round(float(s["loss"].mean()), 4), set_right=round(float(s["right"].mean()), 4),
                                                         counted_log_loss=round(float(b["loss"].mean()), 4), counted_set_right=round(float(b["right"].mean()), 4),
                                                         difference=round(float(d.mean()), 4), interval_90=interval(d, [(e.game_id, e.team_id) for e in te]))
    law.report.update(chart=name, fitted_to=SPLITS[-1][3], left_out=dict(left_out))
    to.mkdir(parents=True); law.save(to / "entry.json"); weights = version_dir(name) / "chart.json"
    provenance.write(to, spoke="nba_depth_chart", output="entry", version=a.version, scores=scores, settings=law.report,
                     inputs=inputs.described() + [dict(name=f"artifacts/chart/{name}/chart.json", sha256=provenance.file_sha256(weights))])
    for k, v in scores.items():
        print(f"{k:44s} {v}")
    print("weights", dict(zip(E.NAMES, np.round(law.weights, 4).tolist())))
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Fit the every-change law and store it as a new version: python scripts/fit_change.py <version> [--chart <chart version>]

The events are counted by the walk of the chart named (default: the chart in service), with its numbers and its rule of who was
available, and the personal fouls of the hub's play-by-play. Fitted twice: to 2018-19 .. 2022-23 and scored on 2023-24, where the
form was chosen; and to 2018-19 .. 2023-24 and scored on 2024-25, the confirmation. The second fit is the one stored, with a parity
file: changes of 2024-25 with each bench player's inputs and chance, for a reader to recompute. Later seasons are not read. A version
is never overwritten; no script puts one in service yet (its pregame tables must first be agreed and declared with the hub)."""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nba_depth_chart import change as K, provenance  # noqa: E402
from nba_depth_chart.build import Inputs, in_service, version_dir  # noqa: E402
from nba_depth_chart.chart import Chart  # noqa: E402

BEFORE = "2025-07-01"
SPLITS = (("2023-24", 2023, 2024, "2018-19 to 2022-23"), ("2024-25", 2024, 2025, "2018-19 to 2023-24"))   # (scored, last season fitted, season scored, fitted to)
PARITY = 200                                    # changes of the last season scored in the parity file


def summary(law, events) -> dict:
    s = K.score(law, events); w = np.array([e.who_left for e in events])
    by = {k: dict(n_events=int((w == k).sum()), log_loss=round(float(s["loss"][w == k].mean()), 4), set_right=round(float(s["right"][w == k].mean()), 4)) for k in sorted(set(w))}
    return dict(n_events=len(events), log_loss=round(float(s["loss"].mean()), 4), set_right=round(float(s["right"].mean()), 4), by_who_left=by)


def parity(law, events, n=PARITY, seed=0) -> list[dict]:
    pick = sorted(np.random.default_rng(seed).choice(len(events), size=min(n, len(events)), replace=False).tolist()); out = []
    for q in pick:
        e = events[q]; p = law.chances(e.base, e.regimes, e.k)
        out.append(dict(game_id=e.game_id, team_id=int(e.team_id), t=e.t, k=e.k, regimes=[r for r, x in zip(K.REGIMES, e.regimes) if x],
                        bench=[dict(player_id=int(b), inputs=dict(zip(K.BASE, x.astype(float).tolist())), came_in=bool(c), chance=float(pc))
                               for b, x, c, pc in zip(e.bench, e.base, e.came_in, p)]))
    return out


def main() -> int:
    a = argparse.ArgumentParser(description=__doc__.split("\n")[0]); a.add_argument("version"); a.add_argument("--chart", help="the chart whose walk counts the inputs")
    a = a.parse_args(); to = version_dir(a.version, "change")
    if to.exists():
        print(f"{to} exists; a version is never overwritten"); return 1
    name, chart = (a.chart, Chart.load(version_dir(a.chart) / "chart.json")) if a.chart else in_service()
    inputs = Inputs.read(BEFORE); left_out = Counter(); events = inputs.changes(chart.dnp_reason_out, chart.constants, left_out); scores, law = {}, None
    print(f"{len(events):,} changes; left out {dict(left_out)}", flush=True)
    for label, last, season, fitted_to in SPLITS:
        law = K.fit([e for e in events if e.season <= last], constants=chart.constants, dnp_reason_out=chart.dnp_reason_out)
        if not law.report["converged"]:
            print("the fit did not converge", law.report); return 1
        te = [e for e in events if e.season == season]; scores[f"{label}, fitted to {fitted_to}"] = summary(law, te)
        print(label, law.report, json.dumps(scores[f"{label}, fitted to {fitted_to}"]), flush=True)
    law.report.update(chart=name, fitted_to=SPLITS[-1][3], left_out=dict(left_out))
    to.mkdir(parents=True); law.save(to / "change.json")
    (to / "parity.json").write_text(json.dumps(dict(about="changes of 2024-25: each bench player's inputs (change.BASE), the regimes of the change and the chance "
                                                          "under change.json; chances add up to k", changes=parity(law, te)), indent=1))
    weights = version_dir(name) / "chart.json"
    provenance.write(to, spoke="nba_depth_chart", output="change", version=a.version, scores=scores, settings=law.report,
                     inputs=inputs.described() + inputs.described_actions() + [dict(name=f"artifacts/chart/{name}/chart.json", sha256=provenance.file_sha256(weights))])
    for k, v in scores.items():
        print(f"{k:44s} {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

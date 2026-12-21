#!/usr/bin/env python3
"""Fit the chart and store it as a new version: python scripts/fit.py <version> [--plain]

Fitted to every season to 2023-24 and scored on 2024-25, in two halves: before 1 February (used to choose) and after. Later
seasons are not read. --plain leaves out recent minutes, recent play, the replacement history, the earlier games like tonight's,
a starter's first game back and the pair's own history: the chart of the rotation model of December 2026. A version is never
overwritten; scripts/promote.py puts one in service."""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nba_depth_chart import chart as C, provenance  # noqa: E402
from nba_depth_chart.build import Inputs, version_dir  # noqa: E402

LAST_FIT, SCORED, BEFORE, HALF = 2024, 2025, "2025-07-01", pd.Timestamp("2025-02-01")


def scores(chart, ops) -> dict:
    s = C.score(chart, ops); prev = [o.feats[:, C._F["prev_started"]] for o in ops]; late = np.array([o.date >= HALF for o in ops])
    missing = np.array([p.sum() < 5 for p in prev]); same = np.array([(p == o.started).all() for p, o in zip(prev, ops)]); out = {}
    for half, h in (("to 31 January", ~late), ("from 1 February", late), ("season", late | True)):
        for name, g in (("all", missing | True), ("a starter of the last game missing", missing), ("all five there, five changed", ~missing & ~same), ("all five there, unchanged", ~missing & same)):
            k = h & g; out[f"2024-25 {half}: {name}"] = dict(n=int(k.sum()), log_loss=round(float(s["loss"][k].mean()), 4), five_right=round(float(s["exact"][k].mean()), 4), starters_right=round(float(s["hit"][k].mean()), 4))
    return out


def main() -> int:
    a = argparse.ArgumentParser(description=__doc__.split("\n")[0]); a.add_argument("version"); a.add_argument("--plain", action="store_true"); a = a.parse_args(); to = version_dir(a.version)
    if to.exists():
        print(f"{to} exists; a version is never overwritten"); return 1
    inputs = Inputs.read(BEFORE); rows, _ = inputs.walk(); ops = C.openings(rows); plain = dict(vacancy=[], pair=[], priority=[p for p in C.CLOCK if p != "minutes_short_48"]) if a.plain else {}
    chart = C.fit([o for o in ops if o.season <= LAST_FIT], **plain); sc = scores(chart, [o for o in ops if o.season == SCORED])
    if not chart.report["converged"]:
        print("the fit did not converge"); return 1
    to.mkdir(parents=True); chart.save(to / "chart.json")
    provenance.write(to, spoke="nba_depth_chart", output="chart", version=a.version, inputs=inputs.described(), scores=sc,
                     settings=dict(fitted_to="2018-19 to 2023-24", ridge=C.RIDGE, plain=a.plain, **chart.report))
    for k, v in sc.items():
        print(f"{k:68s} {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

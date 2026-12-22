#!/usr/bin/env python3
"""The one entry point the hub runs nightly: bring the depth chart up to every game played before today.

Writes one version directory (history, current, replacements, the weights, provenance.json; and history_pairs when the chart
in service weighs a pair's own history) into this spoke's handoff folder and last_run.json beside them. Who was available, and the
numbers the games are walked with, are the chart's own (``Chart.dnp_reason_out``, ``Chart.constants``). Does nothing when neither
the inputs, the weights nor the code have changed. Exits 1 on failure."""
import hashlib
import json
import shutil
import sys
import traceback
from datetime import date, datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nba_depth_chart import provenance  # noqa: E402
from nba_depth_chart.build import Inputs, in_service, version_dir  # noqa: E402
from nba_depth_chart.hub import OUT  # noqa: E402
from nba_depth_chart.tables import check, current_tables, history_table, next_rows, pairs_table  # noqa: E402


def build() -> tuple[str, bool]:
    """(version, whether it is new)"""
    name, chart = in_service(); inputs = Inputs.read(date.today().isoformat()); seen = inputs.described(); weights = version_dir(name) / "chart.json"
    seen.append(dict(name=f"artifacts/chart/{name}/chart.json", sha256=provenance.file_sha256(weights)))
    key = hashlib.sha256(json.dumps([seen, provenance.code()["tree_sha256"]], sort_keys=True).encode()).hexdigest()[:12]
    version = f"{inputs.games.game_date.max():%Y-%m-%d}_{key}"; to = OUT / version
    if (to / provenance.FILE).exists():
        return version, False
    rows, history = inputs.walk(chart.dnp_reason_out, chart.constants); tables = {"history": history_table(chart, rows)}
    tables["current"], tables["replacements"] = current_tables(chart, next_rows(history, rows))
    if chart.pair_history:
        tables["history_pairs"] = pairs_table(rows, chart.constants)
    check(tables)
    tmp = OUT / f".{version}.partial"; shutil.rmtree(tmp, ignore_errors=True); tmp.mkdir(parents=True)
    for n, d in tables.items():
        d.to_parquet(tmp / f"{n}.parquet", index=False)
    shutil.copy2(weights, tmp / "chart.json")
    provenance.write(tmp, spoke="nba_depth_chart", output="nba_depth_chart", version=version, inputs=seen, settings=dict(chart=name, last_game_date=f"{inputs.games.game_date.max():%Y-%m-%d}", rows={n: len(d) for n, d in tables.items()}),
                     scores=json.loads((version_dir(name) / provenance.FILE).read_text())["scores"])
    tmp.rename(to)
    return version, True


def main() -> int:
    started = datetime.now(timezone.utc).isoformat(timespec="seconds"); version, new, failures = None, False, []
    try:
        version, new = build()
    except Exception as e:                                                                         # noqa: BLE001 (the hub reads the failure from last_run.json)
        traceback.print_exc(); failures.append(f"nba_depth_chart: {type(e).__name__}: {e}")
    status = dict(started_at=started, finished_at=datetime.now(timezone.utc).isoformat(timespec="seconds"), version=version, built=int(new), unchanged=int(not new and not failures), failed=len(failures), failures=failures)
    OUT.mkdir(parents=True, exist_ok=True); (OUT / "last_run.json").write_text(json.dumps(status, indent=1)); print(json.dumps(status))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""The one entry point the hub runs nightly: bring the depth chart up to every game played before today.

Writes one version directory (history, current, replacements, the weights, provenance.json; history_pairs when the chart in
service weighs a pair's own history; history_window and current_window when its network reads the players' windows; entries,
history_replacements, history_own and the entry law's weights when an entry law is in service) into this spoke's handoff
folder and last_run.json beside them. Who was available, and the numbers the games are walked with, are the chart's own
(``Chart.dnp_reason_out``, ``Chart.constants``). Does nothing when neither the inputs, the weights nor the code have changed. Exits 1
on failure."""
import hashlib
import json
import shutil
import sys
import traceback
from datetime import date, datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nba_depth_chart import provenance  # noqa: E402
from nba_depth_chart.build import Inputs, change_in_service, entry_in_service, in_service, version_dir  # noqa: E402
from nba_depth_chart.hub import OUT  # noqa: E402
from nba_depth_chart.tables import (check, current_tables, entries_table, history_table, in_game_tables, next_rows, pairs_table, unlisted_table,  # noqa: E402
                                    window_table)


def build() -> tuple[str, bool]:
    """(version, whether it is new)"""
    name, chart = in_service(); law = entry_in_service(); every = change_in_service(); today = date.today().isoformat(); inputs = Inputs.read(today); seen = inputs.described()
    weights = {"chart.json": (f"artifacts/chart/{name}/chart.json", version_dir(name) / "chart.json")}
    if law is not None:
        if (law[1].constants, law[1].dnp_reason_out) != (chart.constants, chart.dnp_reason_out):
            raise ValueError(f"the entry law {law[0]} was not counted with the numbers of the chart {name}")
        weights["entry.json"] = (f"artifacts/entry/{law[0]}/entry.json", version_dir(law[0], "entry") / "entry.json")
    if every is not None:
        if law is None or (every[1].constants, every[1].dnp_reason_out) != (chart.constants, chart.dnp_reason_out):
            raise ValueError(f"the every-change law {every[0]} needs an entry law in service and the numbers of the chart {name}")
        weights["change.json"] = (f"artifacts/change/{every[0]}/change.json", version_dir(every[0], "change") / "change.json")
    seen += [dict(name=n, sha256=provenance.file_sha256(f)) for n, f in weights.values()]
    key = hashlib.sha256(json.dumps([seen, provenance.code()["tree_sha256"]], sort_keys=True).encode()).hexdigest()[:12]
    version = f"{inputs.games.game_date.max():%Y-%m-%d}_{key}"; to = OUT / version
    if (to / provenance.FILE).exists():
        return version, False
    rows, history = inputs.walk(chart.dnp_reason_out, chart.constants); tables = {"history": history_table(chart, rows)}
    nxt = next_rows(history, rows, today); tables["current"], tables["replacements"] = current_tables(chart, nxt)
    if chart.pair_history:
        tables["history_pairs"] = pairs_table(rows, chart.constants)
    if chart.window:
        tables["history_window"], tables["current_window"] = window_table(rows), window_table(nxt, "current")
    if law is not None:
        c = None if every is None else every[1]
        tables["entries"] = entries_table(law[1], chart, nxt, c); tables["history_replacements"], tables["history_own"] = in_game_tables(law[1], rows, c)
        if c is not None:
            tables["entries_unlisted"] = unlisted_table(law[1], c, history)
    check(tables)
    tmp = OUT / f".{version}.partial"; shutil.rmtree(tmp, ignore_errors=True); tmp.mkdir(parents=True)
    for n, d in tables.items():
        d.to_parquet(tmp / f"{n}.parquet", index=False)
    for n, (_, f) in weights.items():
        shutil.copy2(f, tmp / n)
    settings = dict(chart=name, **({} if law is None else dict(entry=law[0])), **({} if every is None else dict(change=every[0])), last_game_date=f"{inputs.games.game_date.max():%Y-%m-%d}", rows={n: len(d) for n, d in tables.items()})
    scores = json.loads((version_dir(name) / provenance.FILE).read_text())["scores"]
    if law is not None:
        scores = {**scores, **{f"entry law, {k}": v for k, v in json.loads((version_dir(law[0], "entry") / provenance.FILE).read_text())["scores"].items()}}
    if every is not None:
        scores = {**scores, **{f"every-change law, {k}": v for k, v in json.loads((version_dir(every[0], "change") / provenance.FILE).read_text())["scores"].items()}}
    provenance.write(tmp, spoke="nba_depth_chart", output="nba_depth_chart", version=version, inputs=seen, settings=settings, scores=scores)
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

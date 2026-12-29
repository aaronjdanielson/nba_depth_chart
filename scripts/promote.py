#!/usr/bin/env python3
"""Put a fitted version in service. Only when the user decides.

    python scripts/promote.py <version> "<reason>"            a chart (artifacts/chart/<version>)
    python scripts/promote.py --entry <version> "<reason>"    an entry law (artifacts/entry/<version>)
    python scripts/promote.py --change <version> "<reason>"   an every-change law (artifacts/change/<version>), beside an entry law

A law goes in service only with the chart whose numbers it was counted with, and a chart only if the laws in service, if any, were
counted with its numbers: the nightly update could not write its tables otherwise. An every-change law needs an entry law in service:
its tables are written beside the entry law's. Writes docs/production_model.md again."""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nba_depth_chart import describe  # noqa: E402
from nba_depth_chart.build import IN_SERVICE, version_dir  # noqa: E402
from nba_depth_chart.chart import Chart  # noqa: E402
from nba_depth_chart.change import Change  # noqa: E402
from nba_depth_chart.entry import Entry  # noqa: E402
from nba_depth_chart.provenance import file_sha256  # noqa: E402


def intact(d: Path, name: str) -> bool:
    return file_sha256(d / name) == json.loads((d / "provenance.json").read_text())["outputs"][name]


def main() -> int:
    args = sys.argv[1:]; output = {"--entry": "entry", "--change": "change"}.get(args[0], "chart"); version, reason = args[1:] if output != "chart" else args
    d = version_dir(version, output); name = f"{output}.json"
    if not intact(d, name):
        print(f"{name} is not the file its provenance describes"); return 1
    old = json.loads(IN_SERVICE.read_text()) if IN_SERVICE.exists() else {"history": []}
    entry = dict(output=output, version=version, promoted_at=datetime.now(timezone.utc).isoformat(timespec="seconds"), reason=reason)
    numbers = lambda x: (x.constants, x.dnp_reason_out)                                                        # noqa: E731
    if output == "chart":
        chart = Chart.load(d / name); law = old.get("entry"); every = old.get("change")
        if law and numbers(Entry.load(version_dir(law["version"], "entry") / "entry.json")) != numbers(chart):
            print(f"the entry law in service, {law['version']}, was counted with other numbers: fit one with scripts/fit_entry.py --chart {version} and put both in service")
            return 1
        if every and numbers(Change.load(version_dir(every["version"], "change") / "change.json")) != numbers(chart):
            print(f"the every-change law in service, {every['version']}, was counted with other numbers: fit one with scripts/fit_change.py and put both in service")
            return 1
        new = {**entry, **({"entry": law} if law else {}), **({"change": every} if every else {})}
    elif output == "change":
        law = Change.load(d / name); chart = Chart.load(version_dir(old["version"]) / "chart.json")
        if numbers(law) != numbers(chart):
            print(f"{version} was not counted with the numbers of the chart in service, {old['version']}"); return 1
        if not old.get("entry"):
            print("an every-change law goes in service beside an entry law: none is in service"); return 1
        new = {k: v for k, v in old.items() if k != "history"} | {"change": {k: v for k, v in entry.items() if k != "output"}}
    else:
        law = Entry.load(d / name); chart = Chart.load(version_dir(old["version"]) / "chart.json")
        if (law.constants, law.dnp_reason_out) != (chart.constants, chart.dnp_reason_out):
            print(f"{version} was not counted with the numbers of the chart in service, {old['version']}"); return 1
        new = {k: v for k, v in old.items() if k != "history"} | {"entry": {k: v for k, v in entry.items() if k != "output"}}
    IN_SERVICE.write_text(json.dumps({**new, "history": old["history"] + [entry]}, indent=1)); print(f"in service: {output} {version}")
    print(f"wrote {describe.write()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

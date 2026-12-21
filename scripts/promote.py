#!/usr/bin/env python3
"""Put a fitted chart in service: python scripts/promote.py <version> "<reason>". Only when the user decides.

Writes docs/production_model.md again for the chart now in service."""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nba_depth_chart import describe  # noqa: E402
from nba_depth_chart.build import IN_SERVICE, version_dir  # noqa: E402
from nba_depth_chart.chart import Chart  # noqa: E402
from nba_depth_chart.provenance import file_sha256  # noqa: E402


def main() -> int:
    version, reason = sys.argv[1:]; d = version_dir(version); stated = json.loads((d / "provenance.json").read_text())["outputs"]["chart.json"]
    if file_sha256(d / "chart.json") != stated:
        print("chart.json is not the file its provenance describes"); return 1
    Chart.load(d / "chart.json"); old = json.loads(IN_SERVICE.read_text()) if IN_SERVICE.exists() else {"history": []}
    entry = dict(output="chart", version=version, promoted_at=datetime.now(timezone.utc).isoformat(timespec="seconds"), reason=reason)
    IN_SERVICE.write_text(json.dumps({**entry, "history": old["history"] + [entry]}, indent=1)); print(f"in service: {version}")
    print(f"wrote {describe.write()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

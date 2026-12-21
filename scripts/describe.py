#!/usr/bin/env python3
"""Write the production model's document: python scripts/describe.py [<version>] [--out <path>]

Without a version, the chart in service, into docs/production_model.md. With one, that version, e.g. to read a candidate before
deciding to promote it (into a file of your choosing; docs/production_model.md describes only the chart in service). Reads only
this repository's files: nothing from the hub."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nba_depth_chart import describe  # noqa: E402


def main() -> int:
    a = argparse.ArgumentParser(description=__doc__.split("\n")[0]); a.add_argument("version", nargs="?"); a.add_argument("--out", type=Path); a = a.parse_args()
    if a.version and not a.out:
        print("a version other than the one in service needs --out: docs/production_model.md describes the chart in service"); return 1
    print(f"wrote {describe.write(a.version, a.out or describe.DOC)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Runs with no hub and no network. Replace with real tests as the spoke grows."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def test_package_imports():
    import nba_depth_chart  # noqa: F401
    from nba_depth_chart import hub, provenance  # noqa: F401


def test_provenance_hashes_outputs(tmp_path):
    from nba_depth_chart import provenance
    (tmp_path / "result.csv").write_text("a,b\n1,2\n")
    doc = provenance.write(tmp_path, spoke="nba_depth_chart", output="demo", version="demo-1", inputs=[], settings={})
    assert doc["outputs"]["result.csv"] == provenance.file_sha256(tmp_path / "result.csv")

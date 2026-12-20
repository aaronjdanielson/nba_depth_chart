"""provenance.json, in the format the spoke standard requires (docs/SPOKES.md, "Provenance").
Write one into every output version directory, after the outputs are written."""
from __future__ import annotations

import hashlib
import json
import platform
import subprocess
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

FORMAT = 1
FILE = "provenance.json"
REPO = Path(__file__).resolve().parents[1]
CODE_PATHS = ("nba_depth_chart", "scripts", "spoke.toml", "requirements.lock")
PACKAGES = ("numpy", "pandas", "pyarrow", "scipy")


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def code() -> dict:
    files = []
    for p in CODE_PATHS:
        q = REPO / p
        files += [q] if q.is_file() else [f for f in q.rglob("*.py")] if q.is_dir() else []
    h = hashlib.sha256()
    for f in sorted(files):
        h.update(str(f.relative_to(REPO)).encode() + file_sha256(f).encode())

    def git(*a):
        r = subprocess.run(["git", *a], cwd=REPO, capture_output=True, text=True)
        return r.stdout.strip() if r.returncode == 0 else None
    commit = git("rev-parse", "HEAD")
    return {"tree_sha256": h.hexdigest(), "commit": commit,
            "dirty": True if commit is None else bool(git("status", "--porcelain", "--", *CODE_PATHS))}


def write(directory: Path, *, spoke: str, output: str, version: str, inputs: list, settings: dict,
          scores: dict | None = None) -> dict:
    directory = Path(directory)
    outputs = {f.name: file_sha256(f) for f in sorted(directory.iterdir()) if f.is_file() and f.name != FILE}
    pk = {}
    for name in PACKAGES:
        try:
            pk[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pk[name] = None
    doc = {"provenance": FORMAT, "spoke": spoke, "output": output, "version": version,
           "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "code": code(),
           "environment": {"python": platform.python_version(), "packages": pk}, "inputs": inputs,
           "settings": settings, "scores": scores or {}, "outputs": outputs}
    (directory / FILE).write_text(json.dumps(doc, indent=1, default=str))
    return doc

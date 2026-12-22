"""From the hub's tables to rows, and the weights in service. Shared by the scripts."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from nba_depth_chart import hub
from nba_depth_chart.chart import Chart
from nba_depth_chart.games import Listings, rosters
from nba_depth_chart.history import History, Row, load_games, walk
from nba_depth_chart.provenance import REPO, file_sha256

ARTIFACTS = REPO / "artifacts"
IN_SERVICE = ARTIFACTS / "IN_SERVICE.json"


@dataclass
class Inputs:
    games: pd.DataFrame; box: pd.DataFrame; inactives: pd.DataFrame; seasons: pd.DataFrame; directory: pd.DataFrame

    @staticmethod
    def read(before: str) -> "Inputs":
        return Inputs(hub.games(before), *hub.roster_rows(before), *hub.listings())

    def described(self) -> list[dict]:
        """Name, size and hash of everything read, for provenance."""
        out = []
        for name, d in (("nba.games", self.games), ("nba.box_players", self.box), ("nba.game_inactives", self.inactives), ("nba.players", self.seasons), ("nba.player_directory", self.directory)):
            d = d.sort_values(list(d.columns), key=lambda c: c.astype(str)); out.append(dict(name=name, rows=len(d), sha256=hashlib.sha256(d.to_csv(index=False).encode()).hexdigest()))
        return out + [dict(name=f"standard/player_stints/NBA/{s}.parquet", sha256=file_sha256(hub.stints_path(s))) for s in sorted(self.games.season.unique().tolist())]

    def walk(self, dnp_reason_out: bool = False, constants: dict | None = None) -> tuple[list[Row], History]:
        """Every row, and the history after the last game. ``dnp_reason_out``: who is available, as ``games.rosters``; ``constants``:
        the numbers of the walk. Pass the chart's own (``Chart.dnp_reason_out``, ``Chart.constants``)."""
        h = History(Listings(self.seasons, self.directory), constants)
        return list(walk(load_games(self.games, rosters(self.box, self.inactives, dnp_reason_out), hub.stints), h)), h


def version_dir(version: str) -> Path:
    return ARTIFACTS / "chart" / version


def in_service() -> tuple[str, Chart]:
    version = json.loads(IN_SERVICE.read_text())["version"]
    return version, Chart.load(version_dir(version) / "chart.json")

"""From the hub's tables to rows, and the weights in service. Shared by the scripts."""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from nba_depth_chart import hub
from nba_depth_chart.chart import Chart
from nba_depth_chart.entry import Entry, Event, game_events
from nba_depth_chart.games import Listings, rosters
from nba_depth_chart.history import History, Row, load_games, walk
from nba_depth_chart.provenance import REPO, file_sha256

ARTIFACTS = REPO / "artifacts"
IN_SERVICE = ARTIFACTS / "IN_SERVICE.json"


@dataclass
class Inputs:
    games: pd.DataFrame; box: pd.DataFrame; inactives: pd.DataFrame; seasons: pd.DataFrame; directory: pd.DataFrame
    postseason: tuple = ()                      # the seasons (end years) whose play-in and playoff games are read too

    @staticmethod
    def read(before: str, postseason=()) -> "Inputs":
        """The hub's games before a date: the regular season's, and the play-in and playoff games of the seasons ``postseason`` names."""
        return Inputs(hub.games(before, postseason), *hub.roster_rows(before, postseason), *hub.listings(), tuple(postseason))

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

    def events(self, dnp_reason_out: bool, constants: dict, left_out: Counter | None = None) -> list[Event]:
        """The entry law's events of every played game (``entry.game_events``), from the walk ``walk`` makes with the same
        arguments. ``constants``: all of a chart's numbers (``Chart.constants``)."""
        h = History(Listings(self.seasons, self.directory), constants)
        return [e for r, g in walk(load_games(self.games, rosters(self.box, self.inactives, dnp_reason_out), hub.stints), h, with_games=True)
                for e in game_events(r, g, constants, left_out)]

    def changes(self, dnp_reason_out: bool, constants: dict, left_out: Counter | None = None, net: bool = False) -> list:
        """The every-change law's events of every played game (``change.game_events``), with the fouls of ``hub.actions`` and the
        score of ``hub.scores``; ``net``: with the chart inputs the networks of ``change_net`` read."""
        from nba_depth_chart import change
        seasons = sorted(self.games.season.unique().tolist()); fouls, ejected, scores = {}, {}, {}
        for s in seasons:
            post = int(s) in self.postseason
            f, e = change.fouls(hub.actions(int(s), postseason=post)); fouls.update(f); ejected.update(e); scores.update(change.margins(hub.scores(int(s), post)))
        h = History(Listings(self.seasons, self.directory), constants)
        return [e for r, g in walk(load_games(self.games, rosters(self.box, self.inactives, dnp_reason_out), hub.stints), h, with_games=True)
                for e in change.game_events(r, g, constants, fouls, ejected, scores, left_out, net)]

    def described_actions(self) -> list[dict]:
        """The play-by-play files ``changes`` reads, for provenance."""
        return [dict(name=f"nba/pbp/00/{s}.parquet", sha256=file_sha256(hub.ACTIONS / f"{s}.parquet")) for s in sorted(self.games.season.unique().tolist())]


def version_dir(version: str, output: str = "chart") -> Path:
    return ARTIFACTS / output / version


def in_service() -> tuple[str, Chart]:
    version = json.loads(IN_SERVICE.read_text())["version"]
    return version, Chart.load(version_dir(version) / "chart.json")


def change_in_service():
    """The every-change law in service and its version (``change.Change``); None until one is promoted."""
    from nba_depth_chart.change import Change
    d = json.loads(IN_SERVICE.read_text()).get("change")
    return None if d is None else (d["version"], Change.load(version_dir(d["version"], "change") / "change.json"))


def entry_in_service() -> tuple[str, Entry] | None:
    """The entry law in service and its version; None until one is promoted."""
    d = json.loads(IN_SERVICE.read_text()).get("entry")
    return None if d is None else (d["version"], Entry.load(version_dir(d["version"], "entry") / "entry.json"))

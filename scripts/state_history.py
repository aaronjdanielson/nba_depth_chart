#!/usr/bin/env python3
"""The chart's state before every past team-game of some seasons, for a reader who replays past games from another available set
than the one that played (the rotation model's replays from the injury report).

    python scripts/state_history.py                     # 2024-25
    python scripts/state_history.py --seasons 2019 2025 # 2018-19 to 2024-25
    python scripts/state_history.py --chart <version> --out <folder>   # a stored chart not in service, for a trial, outside the handoff
    python scripts/state_history.py --postseason --against 2024-25_f61888820831    # 2024-25 with its play-in and playoff games

Writes one version directory, <first season>_<last season>_<hash of inputs, weights, code and seasons> (one season: <season>_<hash>),
under the hub's handoff folder, beside this spoke's nightly versions (``hub.OUT``'s sibling ``nba_depth_chart_state``):

state_history_current.parquet        ``current`` as it stood on the morning of each game (``tables.state_walk``)
state_history_replacements.parquet   ``replacements`` likewise
state_history_entries.parquet        ``entries`` likewise, its scores (``tables.state_entries``), with the every-change law in service
state_history_unlisted.parquet       ``entries_unlisted`` as it stood on the morning of each date (game_date), likewise
entry.json, change.json              the laws in service, with the every-change law
history.parquet                      ``history`` of the same seasons, every game: the season's log a reader of the state needs
history_window.parquet, state_history_window.parquet
                                     each player's window before every game, and in its state (``tables.window_table``), for a chart
                                     whose network reads the window
chart.json                           the chart in service (or ``--chart``), whose inputs the tables carry
provenance.json

Run only when asked: it is not part of the nightly update, and past seasons change only with the chart in service or the hub's
games. The state is over the game's own list (known before it), with the last game's available players. Before writing it checks that
(1) the state before every game, with the game's available players, gives that game's ``history`` rows exactly, and (2) on one
date of each season the state equals what the nightly update would have published that morning, from a walk of the earlier games
only: every column for a team whose list is its last game's, the inputs of the players on both lists for one whose list changed
(no result of the game or a later one is in its state); with the every-change law, (3) the scores of the state's pairs and players
available for the game equal those of the game's own ``history_replacements`` and ``history_own``, and check 2 covers the entries
and the unlisted table too. Exits 1 on failure.

With --postseason the walk goes on through the seasons' play-in and playoff games (game ids 005 and 004, after the regular season), so
the state before each of them holds the earlier ones and nothing later; the version is <season>_postseason_<hash>. Check 2 is also run
on a date of the postseason, and (4) the regular-season rows of every table must equal those of the stored version --against (the same
seasons without the postseason). Its provenance reports the chart's log loss over the starting fives, and the every-change law's over the
changes, of the play-in and playoff games against the regular season's: both were fitted on regular-season games only."""
import argparse
import hashlib
import json
import shutil
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nba_depth_chart import hub, provenance  # noqa: E402
from nba_depth_chart.build import Inputs, change_in_service, entry_in_service, in_service, version_dir  # noqa: E402
from nba_depth_chart.chart import Chart  # noqa: E402
from nba_depth_chart.games import Listings, rosters  # noqa: E402
from nba_depth_chart.history import History, load_games  # noqa: E402
from nba_depth_chart.tables import (KEYS, change_columns, check, current_tables, entries_table, history_table, in_game_tables, next_rows, state_cut,  # noqa: E402
                                    state_entries, state_tables, state_walk, unlisted_table, window_table)

OUT = hub.OUT.parent / "nba_depth_chart_state"
NO_LEAK = 1e-9                  # check 2: largest difference allowed (the same sums taken in another order)


def label(s: int) -> str:
    return f"{s - 1}-{s % 100:02d}"


def _numbers(a: pd.DataFrame, b: pd.DataFrame, keys: list[str]) -> tuple[float, int, int]:
    """(largest difference over the numeric columns both have, rows of ``b``, those of them found in ``a``)"""
    m = a.merge(b, on=keys, suffixes=("", "_b")); cols = [c for c in b.columns if c not in keys and c in a.columns and pd.api.types.is_numeric_dtype(b[c])]
    d = [float(np.nanmax(np.abs(m[c].astype(float).to_numpy() - m[c + "_b"].astype(float).to_numpy()), initial=0.0)) for c in cols]
    if any(bool((m[c].isna() != m[c + "_b"].isna()).any()) for c in cols):
        d.append(float("inf"))
    return max(d, default=0.0), len(b), len(m)


def no_leak(chart, cur: pd.DataFrame, rep: pd.DataFrame, games: pd.DataFrame, day: pd.Timestamp, laws=None, ent=None, unl=None, postseason=()) -> float:
    """Check 2 on one date: the state before its games against ``current_tables`` of a walk of the games before it. Every column,
    for a team whose list is its last game's; the inputs of the players on both lists, for one whose list changed. With ``laws``
    (entry, change), the same for the entries, and the unlisted table of the date against that of the walk."""
    rows, h = Inputs.read(f"{day:%Y-%m-%d}", postseason).walk(chart.dnp_reason_out, chart.constants); nxt = next_rows(h, rows, day); c2, r2 = current_tables(chart, nxt)
    ids = set(games.game_id[games.game_date == day].astype(str)); c, r = cur[cur.game_id.astype(str).isin(ids)], rep[rep.game_id.astype(str).isin(ids)]
    worst, same, changed = 0.0, [], []
    for team, mine in c.groupby("team_id"):
        theirs = c2[c2.team_id == team]
        (same if set(mine.person_id) == set(theirs.person_id) else changed).append(team)
        if team in changed:
            d, n, f = _numbers(mine[["team_id", "person_id", *chart.features]], theirs[["team_id", "person_id", *chart.features]], ["team_id", "person_id"])
            worst = max(worst, d if f == len(set(mine.person_id) & set(theirs.person_id)) else float("inf"))
    pairs = [(c, c2, ["team_id", "person_id"]), (r, r2, ["team_id", "out_person_id", "in_person_id"])]
    if laws is not None:
        e = ent[ent.game_id.astype(str).isin(ids)]; e2 = entries_table(laws[0], chart, nxt, laws[1])[[x for x in e.columns if x not in ("game_id", "game_date")]]
        pairs.append((e, e2, ["team_id", "out_person_id", "in_person_id"]))
        u, u2 = unl[unl.game_date == day].drop(columns="game_date"), unlisted_table(laws[0], laws[1], h); d, n, f = _numbers(u, u2, ["out_step", "in_step"])
        worst = max(worst, d if n == f == len(u) == 25 else float("inf"))
    for a, b, keys in pairs:
        a, b = a[a.team_id.isin(same)], b[b.team_id.isin(same)]; d, n, f = _numbers(a, b, keys); worst = max(worst, d if n == f == len(a) else float("inf"))
    print(f"check 2, {day:%Y-%m-%d}: {len(same)} teams with the last game's list, every column; {len(changed)} with another list, the inputs of "
          f"players on both; largest difference {worst:.2e}", flush=True)
    return worst if same else float("inf")


def check_three(laws, ent: pd.DataFrame, rows: list) -> float:
    """Check 3: for the pairs and players available for each game, the state's every-change scores against the game's own in-game
    tables (``in_game_tables`` of the walk's rows): the state is over the same inputs, so they agree but for the order of sums."""
    rep, own = in_game_tables(laws[0], rows, laws[1]); pc, oc = change_columns(); keys = ["game_id", "team_id", "out_person_id", "in_person_id"]
    m = ent[keys + pc].merge(rep[keys + pc], on=keys, suffixes=("", "_g")); worst = 0.0 if len(m) == len(rep) else float("inf")
    o = ent[keys + [c for c in oc if c != "minutes_long_48"] + ["minutes_long_48"]].merge(own.rename(columns={"person_id": "in_person_id"}), on=["game_id", "team_id", "in_person_id"], suffixes=("", "_g"))
    for frame, cols in ((m, pc), (o, oc)):
        for c in cols:
            worst = max(worst, float(np.nanmax(np.abs(frame[c].to_numpy() - frame[c + "_g"].to_numpy()), initial=0.0)))
    return worst


def _post(game_ids) -> np.ndarray:
    return np.array([str(g)[:3] in hub.POSTSEASON for g in game_ids], dtype=bool)


def same_as(tables: dict, against: Path) -> float:
    """Check 4: the regular-season rows of every table against those of a stored version without the postseason: the same keys,
    and the largest difference over the numeric columns (inf if a table or a row is missing)."""
    worst, first = 0.0, None
    if "history" in tables:
        h = tables["history"]; first = h.game_date[_post(h.game_id)].min()
    for n, d in tables.items():
        f = against / f"{n}.parquet"
        if not f.exists():
            return float("inf")
        b = pd.read_parquet(f); mine = d[d.game_date < first] if n == "state_history_unlisted" else d[~_post(d.game_id)]
        diff, rows, found = _numbers(mine, b, KEYS[n]); worst = max(worst, diff if rows == found == len(mine) == len(b) else float("inf"))
    return worst


def postseason_scores(chart, every, rows: list, inputs) -> dict:
    """The chart's log loss over the starting fives of the play-in and playoff team-games and of the regular season of the same
    seasons, and the every-change law's over their changes (the walk's, as ``Inputs.changes``)."""
    from nba_depth_chart import chart as C, change as K
    ops = C.openings(rows, chart.constants); s = C.score(chart, ops); p = _post([o.key[0] for o in ops]); out = {}
    for name, m in (("regular season", ~p), ("play-in and playoffs", p)):
        out[f"chart, {name}"] = dict(team_games=int(m.sum()), log_loss=round(float(s["loss"][m].mean()), 4), five_right=round(float(s["exact"][m].mean()), 4))
    if every is not None:
        seasons = {r.season for r in rows}; ev = [e for e in inputs.changes(chart.dnp_reason_out, chart.constants) if e.season in seasons]
        sc = K.score(every[1], ev); q = _post([e.game_id for e in ev]); w = np.array([e.who_left for e in ev])
        for name, m in (("regular season", ~q), ("play-in and playoffs", q)):
            out[f"every-change law, {name}"] = dict(changes=int(m.sum()), log_loss=round(float(sc["loss"][m].mean()), 4), set_right=round(float(sc["right"][m].mean()), 4),
                                                    by_who_left={k: round(float(sc["loss"][m & (w == k)].mean()), 4) for k in sorted(set(w[m]))})
    return out


def build(seasons: list[int], version_of: str | None = None, out: Path = OUT, postseason: bool = False, against: Path | None = None) -> str:
    """``version_of``: a stored chart (default the one in service); one not in service is written only outside the handoff (``out``).
    ``postseason``: through the seasons' play-in and playoff games, checked against the stored version ``against`` (a folder)."""
    if postseason and against is None:
        raise ValueError("the postseason's state is checked against a stored version of the same seasons without it (--against)")
    name, chart = in_service()
    if version_of is not None and version_of != name:
        if Path(out).resolve().is_relative_to(hub.OUT.parent.resolve()):
            raise ValueError(f"{version_of} is not in service: its state goes to a folder of its own (--out), not the hub's handoff")
        name, chart = version_of, Chart.load(version_dir(version_of) / "chart.json")
    post = tuple(seasons) if postseason else (); inputs = Inputs.read(date.today().isoformat(), post); seen = inputs.described()
    law, every = entry_in_service(), change_in_service()
    laws = None if every is None or law is None else (law[1], every[1]); files = {"chart.json": version_dir(name) / "chart.json"}
    if laws is not None:
        if version_of is not None and version_of != in_service()[0]:
            raise ValueError("the every-change law's state is written only with the chart in service")
        files |= {"entry.json": version_dir(law[0], "entry") / "entry.json", "change.json": version_dir(every[0], "change") / "change.json"}
    seen += [dict(name=n, sha256=provenance.file_sha256(f)) for n, f in files.items()]
    key = hashlib.sha256(json.dumps([seen, provenance.code()["tree_sha256"], seasons] + (["postseason"] if postseason else []), sort_keys=True).encode()).hexdigest()[:12]
    version = (f"{label(seasons[0])}_{label(seasons[-1])}" if len(seasons) > 1 else label(seasons[0])) + ("_postseason" if postseason else "") + f"_{key}"
    to = Path(out) / version
    if (to / provenance.FILE).exists():
        print(f"{version} exists"); return version
    h = History(Listings(inputs.seasons, inputs.directory), chart.constants)
    games = load_games(inputs.games, rosters(inputs.box, inputs.inactives, chart.dnp_reason_out), hub.stints)
    pairs, rows, unl = [], [], {}
    for s, r in state_walk(games, h, set(seasons)):
        if r.season in seasons:
            rows.append(r)
            if s is not None:
                pairs.append((s, r))
                if laws is not None and r.date not in unl:        # the league's means before the date's games: none of its results yet
                    unl[r.date] = unlisted_table(laws[0], laws[1], h).assign(game_date=r.date)
    print(f"walked: {len(rows)} team-games of {', '.join(map(label, seasons))}, {len(pairs)} with a state", flush=True)
    tables = {"history": history_table(chart, rows)}
    tables["state_history_current"], tables["state_history_replacements"] = state_tables(chart, pairs); three = None
    if chart.window:
        tables["history_window"] = window_table(rows)
        w = window_table([s for s, _ in pairs], "current"); w.insert(0, "game_id", np.concatenate([np.full(len(s.members), r.game_id, dtype=object) for s, r in pairs]))
        tables["state_history_window"] = w                        # the state's windows, keyed by the game they precede; their days are counted to its date
    if laws is not None:
        tables["state_history_entries"] = state_entries(laws[0], chart, pairs, laws[1]); tables["state_history_unlisted"] = pd.concat(unl.values(), ignore_index=True)
        three = check_three(laws, tables["state_history_entries"], [r for _, r in pairs])
        print(f"check 3: the state's scores against the games' own in-game tables, largest difference {three:.2e}", flush=True)
        if not three <= NO_LEAK:
            raise RuntimeError("check 3 failed: the state's every-change scores are not those of the game's own tables")
    a, b = history_table(chart, [state_cut(s, r) for s, r in pairs]), history_table(chart, [r for _, r in pairs]); keys = ["game_id", "team_id", "person_id"]   # check 1
    one = float("inf") if not (a[keys].equals(b[keys]) and all(bool((a[c].isna() == b[c].isna()).all()) for c in a.columns)) else max(
        float(np.nanmax(np.abs(a[c].astype(float).to_numpy() - b[c].astype(float).to_numpy()), initial=0.0)) for c in a.columns if c not in keys and pd.api.types.is_numeric_dtype(a[c]))
    print(f"check 1: the state with each game's available players against its history rows, {len(a)} rows, largest difference {one:.2e}", flush=True)
    if one != 0.0:
        raise RuntimeError("check 1 failed: the state before a game does not give its history rows")
    g = inputs.games[inputs.games.season.isin(seasons)]; two = {}
    for s in seasons:
        d = g[(g.season == s) & ~_post(g.game_id)].game_date.sort_values()
        two[label(s)] = no_leak(chart, tables["state_history_current"], tables["state_history_replacements"], g, d.iloc[len(d) // 2], laws,
                                tables.get("state_history_entries"), tables.get("state_history_unlisted"))
        if not two[label(s)] <= NO_LEAK:
            raise RuntimeError(f"check 2 failed in {label(s)}: the state is not what the nightly update would have published that morning")
        d = g[(g.season == s) & _post(g.game_id)].game_date.sort_values()
        if postseason and len(d):
            k = f"{label(s)} postseason"; two[k] = no_leak(chart, tables["state_history_current"], tables["state_history_replacements"], g, d.iloc[len(d) // 2], laws,
                                                           tables.get("state_history_entries"), tables.get("state_history_unlisted"), post)
            if not two[k] <= NO_LEAK:
                raise RuntimeError(f"check 2 failed in {k}: the state is not what the nightly update would have published that morning")
    four, more = None, {}
    if postseason:
        four = same_as(tables, Path(against)); print(f"check 4: the regular-season rows against {Path(against).name}, largest difference {four:.2e}", flush=True)
        if not four <= NO_LEAK:
            raise RuntimeError("check 4 failed: the regular-season rows are not those of the stored version")
        more = postseason_scores(chart, every, rows, inputs); print(json.dumps(more), flush=True)
    check(tables)
    tmp = Path(out) / f".{version}.partial"; shutil.rmtree(tmp, ignore_errors=True); tmp.mkdir(parents=True)
    for n, d in tables.items():
        d.to_parquet(tmp / f"{n}.parquet", index=False)
    for n, f in files.items():
        shutil.copy2(f, tmp / n)
    settings = dict(chart=name, **({} if laws is None else dict(entry=law[0], change=every[0])), seasons=[label(s) for s in seasons], rows={n: len(d) for n, d in tables.items()},
                    without_state="a team's first game of a season", list="the game's own list (known before it)",
                    available="those of the team's last game (available_last_game), as in current",
                    **(dict(postseason="the play-in (005) and playoff (004) games after the regular season, each state holding the earlier ones", against=Path(against).name)
                       if postseason else {}))
    provenance.write(tmp, spoke="nba_depth_chart", output="nba_depth_chart_state", version=version, inputs=seen, settings=settings,
                     scores={"check 1, largest difference": one, **{f"check 2 {k}, largest difference": v for k, v in two.items()},
                             **({} if three is None else {"check 3, largest difference": three}), **({} if four is None else {"check 4, largest difference": four}),
                             **more})
    tmp.rename(to); print(f"wrote {to}")
    return version


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0]); ap.add_argument("--seasons", type=int, nargs="+", default=[2025],
                                                                                    help="the season's second year: one, or the first and last")
    ap.add_argument("--chart", help="a stored chart version (default the one in service)"); ap.add_argument("--out", type=Path, default=OUT, help="the folder to write in")
    ap.add_argument("--postseason", action="store_true", help="through the seasons' play-in and playoff games")
    ap.add_argument("--against", help="with --postseason: the stored version (a folder name under --out, or a path) of the same seasons without them")
    a = ap.parse_args(); s = a.seasons if len(a.seasons) == 1 else list(range(a.seasons[0], a.seasons[-1] + 1))
    if max(s) >= 2026:
        print("the state of 2025-26 or later is not built: those seasons are not scored", file=sys.stderr); return 1
    against = None if a.against is None else (Path(a.against) if Path(a.against).is_dir() else a.out / a.against)
    build(s, a.chart, a.out, a.postseason, against); return 0


if __name__ == "__main__":
    sys.exit(main())

"""Idea 4 of docs/literature_ideas.md, first step: how much does a player's own past say about when he leaves and comes back?

From the hub's stints, regular season only, walked in date order (a game sees only games of earlier dates). For every starter of
2023-24: the minute of his first exit (end of his opening stint; 12:00 if he plays all of the first quarter) and of his first
return; for every player who comes off the bench in the first half, the minute he first comes in. Each is forecast by

    rank    the league's mean so far for his place among tonight's players (starters by minutes so far, 1 to 5; bench 1 to 3, 4+)
    own     his own past, faded by FADE a game and pulled toward the rank's mean by PRIOR games
    team    own, plus the team's own lean against the league for that place (faded and pulled the same way)

and scored by mean absolute error, and for the starters by how often the forecast first to leave is the one who did.

    python experiments/clock.py

Read-only on the hub; prints only."""
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))         # this repository's package
from nba_depth_chart import hub  # noqa: E402

SEASONS, SCORED, FADE, PRIOR, SEASON_FADE = range(2019, 2025), 2024, 0.9, 3.0, 0.5
Q = 720.0


class Faded:
    """A faded mean per key: value and weight."""
    def __init__(self):
        self.s, self.w = defaultdict(float), defaultdict(float)

    def add(self, k, y):
        self.s[k] = FADE * self.s[k] + y; self.w[k] = FADE * self.w[k] + 1.0

    def season(self):
        for k in self.s:
            self.s[k] *= SEASON_FADE; self.w[k] *= SEASON_FADE

    def mean(self, k, prior, n=PRIOR):
        return (self.s[k] + n * prior) / (self.w[k] + n)


def game_rows(st):
    """Per team-game: starters' first exit and first return, bench players' first entry in the first half, and minutes."""
    out = []
    for (g, t), d in st.groupby(["game_id", "team_id"], sort=False):
        d = d.sort_values(["start_time"]); mins = (d.end_time - d.start_time).groupby(d.player_id).sum() / 60.0
        first = d.groupby("player_id").start_time.min(); starters = first.index[first == 0.0].tolist()
        if len(starters) != 5:
            continue
        ex, back = {}, {}
        for p in starters:
            s = d[d.player_id == p].sort_values("start_time"); ex[p] = min(s.end_time.iloc[0], Q)
            later = s.start_time[s.start_time > ex[p]]                # a stint split at the quarter is not a return: none counted then
            back[p] = float(later.iloc[0]) if len(later) and ex[p] < Q else np.nan
        bench = {p: float(v) for p, v in first.items() if 0 < v < 2 * Q}
        out.append((g, t, starters, ex, back, bench, mins.to_dict()))
    return out


def main():
    dates = hub.games("2024-07-01").set_index("game_id").game_date
    res = defaultdict(list); lead = defaultdict(list)
    own = {k: Faded() for k in ("exit", "back", "entry")}; team = {k: Faded() for k in ("exit", "back", "entry")}
    league = {k: defaultdict(lambda: [0.0, 0.0]) for k in ("exit", "back", "entry")}; minutes = Faded()
    for season in SEASONS:
        st = hub.stints(season); st = st[st.game_id.str.startswith("002")]
        rows = game_rows(st); rows.sort(key=lambda r: str(dates.get(r[0], "")))
        for f in [*own.values(), *team.values(), minutes]:
            f.season()
        for day, day_rows in pd.Series(rows, dtype=object).groupby([str(dates.get(r[0], "")) for r in rows]):
            todo = []
            for g, t, starters, ex, back, bench, mins in day_rows:
                srank = {p: q + 1 for q, p in enumerate(sorted(starters, key=lambda p: -minutes.mean(p, 24.0)))}
                order = sorted(bench, key=lambda p: -minutes.mean(p, 12.0)); brank = {p: min(q + 1, 4) for q, p in enumerate(order)}
                for kind, ys, rank in (("exit", ex, srank), ("back", back, srank), ("entry", bench, brank)):
                    fc = {}
                    for p, y in ys.items():
                        if np.isnan(y):
                            continue
                        L = league[kind][rank[p]]; base = L[0] / L[1] if L[1] else np.nanmean([v for v in ys.values()])
                        o = own[kind].mean(p, base); tm = o + team[kind].mean((t, rank[p]), 0.0, 10.0)
                        fc[p] = (base, o, tm)
                        if season == SCORED:
                            res[kind].append((y, base, o, tm))
                        todo.append((kind, p, t, rank[p], y, base))
                    if kind == "exit" and season == SCORED and len(fc) == 5:
                        first = min(ex.values()); who = {p for p, y in ex.items() if y == first}
                        if first < Q:
                            lead["exit"].append(tuple(min(fc, key=lambda p: fc[p][m]) in who for m in range(3)))
                todo.append(("minutes", mins, None, None, None, None))
            for kind, p, t, r, y, base in todo:                     # the day's results, after all of its forecasts
                if kind == "minutes":
                    for q, m in p.items():
                        minutes.add(q, m)
                    continue
                own[kind].add(p, y); team[kind].add((t, r), y - base); league[kind][r][0] += y; league[kind][r][1] += 1
        print(f"season {season}: {len(rows)} team-games", flush=True)
    for kind in ("exit", "back", "entry"):
        a = np.array(res[kind]) / 60.0; e = np.abs(a[:, 1:] - a[:, [0]]).mean(0)
        print(f"{kind}: n {len(a)}, observed mean {a[:, 0].mean():.2f} min; mean absolute error, rank {e[0]:.2f}, own {e[1]:.2f}, team {e[2]:.2f}")
    a = np.array(lead["exit"], float).mean(0)
    print(f"first starter to leave, right: rank {a[0]:.3f}, own {a[1]:.3f}, team {a[2]:.3f} (n {len(lead['exit'])})")


if __name__ == "__main__":
    main()

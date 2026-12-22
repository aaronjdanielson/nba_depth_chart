#!/usr/bin/env python3
"""The three depth charts of docs/depth_chart.pdf ("Three depth charts"): Denver and Boston before their first games after 21 December
2026, with the players of their last games, and San Antonio before its game of 21 December, with who could play as recorded. The
chart is 2026-12-22_last_game and the games are those before 22 December 2026, so a later chart or later games do not change them.

Kept as the record behind that section. It is not part of the spoke: the package does not import it and the nightly update does not
run it. It reads the hub read-only and writes nothing. Run it with this repository's package: python <this script>"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nba_depth_chart import hub  # noqa: E402
from nba_depth_chart.build import Inputs, version_dir  # noqa: E402
from nba_depth_chart.chart import _F, Chart, five_context, projected_build  # noqa: E402
from nba_depth_chart.replacement import VACANCY, edges, pair_inputs, rates, vacancy_inputs  # noqa: E402
from nba_depth_chart.tables import next_rows, start_probabilities  # noqa: E402

VERSION, BEFORE = "2026-12-22_last_game", "2026-12-22"
DEN, BOS, SAS = 1610612743, 1610612738, 1610612759
chart = Chart.load(version_dir(VERSION) / "chart.json"); k = chart.constants
rows, history = Inputs.read(BEFORE).walk(chart.dnp_reason_out, k); names = hub.names()
nxt = {r.team_id: r for r in next_rows(history, rows)}


def law(r, available, opponent=None):
    """(the fives with their chances, best first; each player's chance)"""
    two, five = pair_inputs(r.feats, r.roles, r.pairs, k), five_context(r.feats, r.roles, r.past)
    lp, Z = chart.log_probs(chart.scores(r.feats, r.roles, r.pairs, available, opponent, r.members, r.past), r.roles, available, two, five)
    order = np.argsort(-lp)
    return [(Z[o].astype(bool), float(np.exp(lp[o]))) for o in order], np.exp(lp) @ Z


def without(r, i):
    left = r.available.copy(); left[i] = False
    return start_probabilities(chart, r, left, pair=pair_inputs(r.feats, r.roles, r.pairs, k), five=five_context(r.feats, r.roles, r.past))


def name(r, i):
    return names.get(int(r.members[i]), str(r.members[i]))


def five_names(r, z):
    return ", ".join(name(r, i) for i in np.flatnonzero(z))


# Denver: the starters, who stands behind each (counted e_ij) and who would start in his place (predicted p_j(A \ {i}))
r = nxt[DEN]; fives, p = law(r, r.available); e = edges(r.pairs, r.roles, k); A = r.available
print(f"Denver, last game {pd.Timestamp(r.date).date()}: {five_names(r, fives[0][0])} {fives[0][1]:.4f}; "
      f"the others at most {max(p[j] for j in np.flatnonzero(A & ~fives[0][0])):.4f}")
for i in np.flatnonzero(fives[0][0]):
    q = without(r, i); cand = [j for j in np.flatnonzero(A) if j != i and not fives[0][0][j]]
    behind = sorted(cand, key=lambda j: -e[i, j])[:2]; instead = sorted(cand, key=lambda j: -(q[j] - p[j]))[:2]
    print(f"  {name(r, i)}: in a row {r.feats[i, _F['start_run']]:.0f} | behind " + ", ".join(f"{name(r, j)} {e[i, j]:.2f}" for j in behind)
          + " | in his place " + ", ".join(f"{name(r, j)} {q[j]:.2f}" for j in instead))
ix = {name(r, i): i for i in range(len(r.members))}; depth = lambda a, b: e[ix[a], ix[b]] + e[ix[b], ix[a]]  # noqa: E731
four = ["Jamal Murray", "Christian Braun", "Cameron Johnson", "Rui Hachimura"]
print(f"  depth edge with Jokic: Bagley {depth('Marvin Bagley III', 'Nikola Jokić'):.2f}; Bagley with the four "
      f"{sum(depth('Marvin Bagley III', b) for b in four):.2f}; Jones Jr. with Hachimura {depth('Derrick Jones Jr.', 'Rui Hachimura'):.2f}, "
      f"with Johnson {depth('Derrick Jones Jr.', 'Cameron Johnson'):.2f}; long start rate of Jones Jr. {r.feats[ix['Derrick Jones Jr.'], _F['start_long']]:.2f}")

# Boston: the open place
r = nxt[BOS]; fives, p = law(r, r.available); ix = {name(r, i): i for i in range(len(r.members))}
print(f"Boston, last game {pd.Timestamp(r.date).date()}:")
for z, c in fives[:3]:
    print(f"  {five_names(r, z)} {c:.4f}")
print(f"  any other {1 - sum(c for _, c in fives[:3]):.4f}; " + ", ".join(f"{n} {p[ix[n]]:.4f}" for n in ("Jordan Walsh", "Luka Garza", "Mitchell Robinson")))
g, rb = ix["Luka Garza"], ix["Mitchell Robinson"]
print(f"  fill Garza -> Robinson {rates(r.pairs, r.roles, k)['fill'][g, rb]:.2f}; Robinson without Garza {without(r, g)[rb]:.4f}")
_, every = law(r, np.ones(len(r.members), bool))
print("  every listed player available: " + ", ".join(f"{n} {every[ix[n]]:.4f}" for n in ("Neemias Queta", "Luka Garza", "Mitchell Robinson")))

# San Antonio on 21 December: two starters missing, the opponent's term as in history.parquet
r = [r for r in rows if r.team_id == SAS and str(pd.Timestamp(r.date).date()) == "2026-12-21"][0]
opp = [projected_build(o.feats, o.roles, o.available) for o in rows if o.game_id == r.game_id and o.team_id == r.opponent][0]
fives, p = law(r, r.available, opp); e = edges(r.pairs, r.roles, k); rt = rates(r.pairs, r.roles, k)
v = vacancy_inputs(r.feats, r.roles, r.pairs, r.available, r.members, r.past, k); ix = {name(r, i): i for i in range(len(r.members))}
W, V = ix["Victor Wembanyama"], ix["Devin Vassell"]; gained = VACANCY.index("starts_gained_missing")
print(f"San Antonio, 21 December 2026, missing Wembanyama and Vassell: " + "; ".join(f"{five_names(r, z)} {c:.4f}" for z, c in fives[:3]))
for n in ("Luke Kornet", "Tobias Harris", "Carter Bryant", "Harrison Barnes", "Tarris Reed Jr."):
    j = ix[n]
    print(f"  {n}: behind Wembanyama e {e[W, j]:.2f} fill {rt['fill'][W, j]:.2f} | behind Vassell e {e[V, j]:.2f} fill {rt['fill'][V, j]:.2f} | "
          f"starts gained {v[j, gained]:+.2f} (Wembanyama {rt['starts_gained'][W, j]:+.2f}) | long start rate {r.feats[j, _F['start_long']]:.2f} | chance {p[j]:.4f}")
print("  the starters who could play: " + ", ".join(f"{n} {p[ix[n]]:.4f}" for n in ("Stephon Castle", "Dylan Harper", "Julian Champagnie")))

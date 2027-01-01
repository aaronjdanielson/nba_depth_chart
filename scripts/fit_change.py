#!/usr/bin/env python3
"""Fit the every-change law and store it as a new version: python scripts/fit_change.py <version> [--chart <chart version>] [--against <change version>] [--net]

The events are counted by the walk of the chart named (default: the chart in service), with its numbers and its rule of who was
available, and the personal fouls and the score of the hub's play-by-play. Fitted twice: to 2018-19 .. 2022-23 and scored on 2023-24, where the
form was chosen; and to 2018-19 .. 2023-24 and scored on 2024-25, the confirmation. The second fit is the one stored, with a parity
file: changes of 2024-25 with each bench player's inputs and chance and the pair inputs, for a reader to recompute. Later seasons are not read. A version
is never overwritten; `scripts/promote.py --change` puts one in service, beside an entry law (tell the hub and the rotation model first).
--against: a stored version (fitted to the same seasons) scored on the same changes of 2024-25, and the difference per change, with a
90% interval from resampling games, overall and by who left.
--net: with the networks of ``change_net`` beside the linear score (docs/literature_ideas.md, idea 8, C3), each fitted from the linear
law of the same seasons; the parity file then also gives each change's chart inputs, who left and their pair history, and picks
some changes with a starter of the team's last game missing (``PARITY_MISSING``)."""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nba_depth_chart import change as K, change_net, provenance  # noqa: E402
from nba_depth_chart.build import Inputs, in_service, version_dir  # noqa: E402
from nba_depth_chart.chart import Chart  # noqa: E402

BEFORE = "2025-07-01"
SPLITS = (("2023-24", 2023, 2024, "2018-19 to 2022-23"), ("2024-25", 2024, 2025, "2018-19 to 2023-24"))   # (scored, last season fitted, season scored, fitted to)
PARITY = 200                                    # changes of the last season scored in the parity file
PARITY_MISSING = 50                             # of them, with --net, changes in which a starter of the team's last game was missing
_OPEN = change_net.chart_names().index("place_open")     # a starter of the last game missing


def summary(law, events) -> dict:
    s = K.score(law, events); w = np.array([e.who_left for e in events])
    by = {k: dict(n_events=int((w == k).sum()), log_loss=round(float(s["loss"][w == k].mean()), 4), set_right=round(float(s["right"][w == k].mean()), 4)) for k in sorted(set(w))}
    return dict(n_events=len(events), log_loss=round(float(s["loss"].mean()), 4), set_right=round(float(s["right"].mean()), 4), by_who_left=by)


def interval(d, games, n=2000, seed=0) -> list[float]:
    """90% interval of the mean of d, resampling games."""
    at = {g: q for q, g in enumerate(dict.fromkeys(games))}; g = np.array([at[x] for x in games]); S, N = np.bincount(g, d), np.bincount(g)
    rng = np.random.default_rng(seed); ms = [S[i].sum() / N[i].sum() for i in (rng.integers(0, len(S), len(S)) for _ in range(n))]
    return [round(float(np.quantile(ms, 0.05)), 4), round(float(np.quantile(ms, 0.95)), 4)]


def against(law, old, events) -> dict:
    """Per change, the log loss under ``law`` less that under ``old``: mean and interval, overall and by who left."""
    d = K.score(law, events)["loss"] - K.score(old, events)["loss"]; w = np.array([e.who_left for e in events]); games = [e.game_id for e in events]
    def one(m):
        return dict(n_events=int(m.sum()), diff=round(float(d[m].mean()), 4), interval_90=interval(d[m], [x for x, y in zip(games, m) if y]))
    return dict(all=one(np.ones(len(d), bool)), by_who_left={k: one(w == k) for k in sorted(set(w))})


def parity(law, events, n=PARITY, seed=0) -> list[dict]:
    rng = np.random.default_rng(seed)
    if law.net is None:
        pick = sorted(rng.choice(len(events), size=min(n, len(events)), replace=False).tolist())
    else:
        missing = np.flatnonzero([bool((e.r[:, _OPEN] > 0).any()) for e in events]); some = rng.choice(missing, size=min(PARITY_MISSING, len(missing)), replace=False)
        rest = rng.choice(np.setdiff1d(np.arange(len(events)), some), size=min(n, len(events)) - len(some), replace=False); pick = sorted(np.r_[some, rest].tolist())
    names = change_net.chart_names(); out = []
    for q in pick:
        e = events[q]; p = law.chances(e.base, e.regimes, e.k, e.pairs, e.net_inputs()); a, b = np.triu_indices(len(e.bench), 1)
        d = dict(game_id=e.game_id, team_id=int(e.team_id), t=e.t, k=e.k, regimes=[r for r, x in zip(K.REGIMES, e.regimes) if x],
                 bench=[dict(player_id=int(b), inputs=dict(zip(K.BASE, x.astype(float).tolist())), came_in=bool(c), chance=float(pc))
                        for b, x, c, pc in zip(e.bench, e.base, e.came_in, p)],
                 pairs=[dict(player_ids=[int(e.bench[i]), int(e.bench[j])], inputs=dict(zip(K.TOGETHER, e.pairs[i, j].astype(float).tolist())))
                        for i, j in zip(a, b) if e.pairs[i, j].any()])
        if law.net is not None:
            for j, x in enumerate(d["bench"]):
                x["chart_inputs"] = dict(zip(names, e.r[j].tolist())); x["pair_history_with_left"] = e.history_out[j].tolist()
            d["left"] = [dict(player_id=int(i), chart_inputs=dict(zip(names, r.tolist()))) for i, r in zip(e.left, e.r_out)]
            d["a_starter_missing"] = bool((e.r[:, _OPEN] > 0).any())
        out.append(d)
    return out


def main() -> int:
    a = argparse.ArgumentParser(description=__doc__.split("\n")[0]); a.add_argument("version"); a.add_argument("--chart", help="the chart whose walk counts the inputs")
    a.add_argument("--against", help="a stored change version to score on the same changes of 2024-25")
    a.add_argument("--net", action="store_true", help="with the networks of change_net (idea 8, C3)")
    a = a.parse_args(); to = version_dir(a.version, "change")
    if to.exists():
        print(f"{to} exists; a version is never overwritten"); return 1
    name, chart = (a.chart, Chart.load(version_dir(a.chart) / "chart.json")) if a.chart else in_service()
    inputs = Inputs.read(BEFORE); left_out = Counter(); events = inputs.changes(chart.dnp_reason_out, chart.constants, left_out, a.net); scores, law = {}, None
    print(f"{len(events):,} changes; left out {dict(left_out)}", flush=True)
    for label, last, season, fitted_to in SPLITS:
        law = K.fit([e for e in events if e.season <= last], constants=chart.constants, dnp_reason_out=chart.dnp_reason_out)
        if not law.report["converged"]:
            print("the fit did not converge", law.report); return 1
        if a.net:
            law = change_net.fit([e for e in events if e.season <= last], law, chart=name)
        te = [e for e in events if e.season == season]; scores[f"{label}, fitted to {fitted_to}"] = summary(law, te)
        print(label, law.report, json.dumps(scores[f"{label}, fitted to {fitted_to}"]), flush=True)
    if a.against:
        old = K.Change.load(version_dir(a.against, "change") / "change.json")
        scores[f"{SPLITS[-1][0]}, less {a.against}"] = against(law, old, te); print(json.dumps(scores[f"{SPLITS[-1][0]}, less {a.against}"]), flush=True)
    law.report.update(chart=name, fitted_to=SPLITS[-1][3], left_out=dict(left_out))
    to.mkdir(parents=True); law.save(to / "change.json")
    (to / "parity.json").write_text(json.dumps(dict(about="changes of 2024-25: each bench player's inputs (change.BASE), the pair inputs (change.TOGETHER, "
                                                          "pairs not listed are zero), the regimes of the change and the chance under change.json; a player whose input started is 1 adds "
                                                          "the starter copy (change.STARTER) to his weights; chances add up to k" + (
                                                              "; with networks (change.json's net), each bench player's chart inputs (net.chart_inputs) and his pair history "
                                                              "with each player who left, in the order of left (net.pair_history), and who left with their chart inputs; "
                                                              "a_starter_missing: a starter of the team's last game was not available" if law.net is not None else ""),
                                                    changes=parity(law, te)), indent=1))
    weights = version_dir(name) / "chart.json"
    provenance.write(to, spoke="nba_depth_chart", output="change", version=a.version, scores=scores, settings=law.report,
                     inputs=inputs.described() + inputs.described_actions() + [dict(name=f"artifacts/chart/{name}/chart.json", sha256=provenance.file_sha256(weights))])
    for k, v in scores.items():
        print(f"{k:44s} {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""A regular starter back from an absence. How often does he start in his first game back, and in his second when he
came off the bench in the first? Fitted seasons (2018-19 .. 2022-23): the record only. 2023-24: the record, and the chance each
fitted form gave him (chart_<form>.pkl in DEPTH_CHART_SCRATCH, written by recent_play_select.py).

Kept as the record behind the chart of recent play in docs/method.md. It is not part of the spoke: the package does not import it and
the nightly update does not run it. It was written for the package as it stood at commit f95b05a, before the chosen inputs entered it,
so run it against an export of that commit:

    git archive f95b05a nba_depth_chart | tar -x -C <folder>
    DEPTH_CHART_REPO=<folder> DEPTH_CHART_SCRATCH=<folder for the openings and fits> python <this script> <form> ...
"""
import os
import pickle
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import recent_play_select as S  # noqa: E402

C = S.C
ops, names = S.load(); ix = {n: 6 + k for k, n in enumerate(names)}
charts = {f: pickle.loads((S.OUT / f"chart_{f}.pkl").read_bytes()) for f in sys.argv[1:]}
CASES = [("first game back", "back0"), ("second game back, came off the bench in the first", "back1_bench"),
         ("third to sixth game back, not started since", "back2_bench")]


def p_start(chart, o):
    s = o.prior @ chart.priority + o.vacancy[:, :len(chart.vacancy)] @ chart.vacancy
    if o.opponent_build is not None:
        s = s + C.build(o.roles) @ (chart.opponent * (o.opponent_build - chart.opponent_mean))
    lp, Z = chart.log_probs(s, o.roles, pair=o.pair)
    return np.exp(lp) @ Z


for label, seasons in (("fitted seasons 2018-19 .. 2022-23", lambda s: s <= S.FIT_TO), ("2023-24", lambda s: s == S.SCORED)):
    print(f"\n== {label}")
    sub = [o for o in ops if seasons(o.season)]
    for case, col in CASES:
        for lo, hi in ((0.5, 1.01), (0.25, 0.5)):
            y, p = [], {f: [] for f in charts}
            for o in sub:
                v = o.vacancy[:, ix[col]]; k = np.flatnonzero((v >= lo) & (v < hi))
                if not len(k):
                    continue
                y += o.started[k].astype(float).tolist()
                if seasons(S.SCORED):
                    for f, ch in charts.items():
                        p[f] += p_start(ch, o)[k].tolist()
            if not y:
                continue
            extra = "  ".join(f"{f}: {100 * np.mean(v):.1f}%" for f, v in p.items() if v)
            print(f"  {case:52s} start rate before {lo:.2f}-{min(hi, 1):.2f}: n={len(y):4d}  started {100 * np.mean(y):5.1f}%   {extra}")

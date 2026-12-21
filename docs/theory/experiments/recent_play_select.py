#!/usr/bin/env python3
"""Forms of the chart of recent play (20 December 2026): fit to 2018-19 .. 2022-23 with the package's fit, score the openings of 2023-24.

    recent_play_select.py fit <form> [<form> ...]   a form is '+'-joined candidate names, or 'base'; writes form_<name>.npz and .json
    recent_play_select.py summary [<ref> <form> ...]  the forms written so far (or those named), against the base (or <ref>)

The candidates (recent_play_build.py) are added after the chart's six vacancy inputs; the chart's priority and pair inputs are always
used. recent_play_rounds.sh runs the three rounds of docs/method.md.

Kept as the record behind the chart of recent play in docs/method.md. It is not part of the spoke: the package does not import it and
the nightly update does not run it. It was written for the package as it stood at commit f95b05a, before the chosen inputs entered it,
so run it against an export of that commit:

    git archive f95b05a nba_depth_chart | tar -x -C <folder>
    DEPTH_CHART_REPO=<folder> DEPTH_CHART_SCRATCH=<folder for the openings and fits> python <this script> ...
"""
import json
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, os.environ["DEPTH_CHART_REPO"])
from nba_depth_chart import chart as C  # noqa: E402

OUT = Path(os.environ["DEPTH_CHART_SCRATCH"])
FIT_TO = int(os.environ.get("S2_FIT_TO", "2023")); SCORED = FIT_TO + 1                  # selection split by default
BASE6 = list(C.VACANCY[:6])
T0 = time.time()


DERIVED = ["gs_long", "gs_short", "pm_long", "pm_short", "strong_slope10", "strong_x10",       # the same on a scale near one
           "gs_short_bench", "gs_short_start", "pm_short_bench", "pm_short_start",          # recent play of a challenger, of an incumbent
           "close_rel_bench", "close_rel_start", "close_short_bench"]                         # trust in close games, of a challenger, of an incumbent


def load():
    d = pickle.loads((OUT / f"ops_to_{SCORED}.pkl").read_bytes()); names = list(d["names"]); ix = {n: k for k, n in enumerate(names)}
    for o in d["ops"]:
        e = o.extra; prev = (o.feats[:, C._F["prev_started"]] > 0).astype(float)
        gss, pms = e[:, ix["gs36_short"]] / 10, e[:, ix["pm48_short"]] / 10
        new = np.stack([e[:, ix["gs36_long"]] / 10, gss, e[:, ix["pm48_long"]] / 10, pms, 10 * e[:, ix["strong_slope"]], 10 * e[:, ix["strong_x_tonight"]],
                        gss * (1 - prev), gss * prev, pms * (1 - prev), pms * prev,
                        e[:, ix["close_rel"]] * (1 - prev), e[:, ix["close_rel"]] * prev, e[:, ix["close_rel_short"]] * (1 - prev)], axis=1)
        o.extra = np.concatenate([e, new], axis=1)
    names += DERIVED
    C.VACANCY.extend(names)                                     # in this process only: the candidates become vacancy inputs 7..
    for o in d["ops"]:
        o.vacancy = np.concatenate([o.vacancy[:, :6], o.extra], axis=1)
    return d["ops"], names


def detail(chart, ops):
    F = C._F; rec = []
    for o in ops:
        s = o.prior @ chart.priority + o.vacancy[:, :len(chart.vacancy)] @ chart.vacancy
        if o.opponent_build is not None:
            s = s + C.build(o.roles) @ (chart.opponent * (o.opponent_build - chart.opponent_mean))
        lp, Z = chart.log_probs(s, o.roles, pair=o.pair); y = int(np.flatnonzero((Z == o.started).all(1))[0])
        prev = o.feats[:, F["prev_started"]] > 0; st = o.started.astype(bool); new = st & ~prev; nmiss, swaps = 5 - int(prev.sum()), int((prev & ~st).sum())
        first = np.nan
        if nmiss == 1 and swaps == 0:
            cand = np.flatnonzero((Z[:, prev] == 1).all(1)); first = float(cand[np.argmax(lp[cand])] == y)
        had = bool((o.feats[new, F["local_rate"]] > 0).all()) if new.any() else True
        group = 0 if nmiss else (1 if swaps else 2)
        bucket = (0 if nmiss == 1 and swaps == 0 else 1 if nmiss == 1 else 2) if nmiss else ((3 if swaps == 1 else 4) if had else 5) if swaps else 6
        rec.append((-lp[y], float(np.argmax(lp) == y), group, bucket, first, o.key[0]))
    loss, exact, group, bucket, first, game = map(np.array, zip(*rec))
    return dict(loss=loss.astype(float), exact=exact.astype(float), group=group.astype(int), bucket=bucket.astype(int), first=first.astype(float), game=game)


def fit_forms(forms):
    ops, names = load(); train = [o for o in ops if o.season <= FIT_TO]; test = [o for o in ops if o.season == SCORED]
    print(f"[{time.time() - T0:4.0f}s] loaded: fit {len(train)}  scored {len(test)}", flush=True)
    for form in forms:
        extra = [] if form == "base" else form.split("+"); unknown = set(extra) - set(names)
        if unknown:
            raise SystemExit(f"unknown candidates {unknown}")
        ch = C.fit(train, vacancy=BASE6 + extra); d = detail(ch, test)
        np.savez(OUT / f"form_{form}.npz", **d)
        (OUT / f"chart_{form}.pkl").write_bytes(pickle.dumps(ch))
        w = dict(zip(C.VACANCY, ch.vacancy.round(4).tolist())); report = dict(form=form, fit=ch.report, weights={k: w[k] for k in BASE6 + extra},
                                                                              pair=dict(zip(C.PAIR, ch.pair.round(4).tolist())), priority=dict(zip(C.PRIORITY, ch.priority.round(4).tolist())))
        (OUT / f"form_{form}.json").write_text(json.dumps(report, indent=1))
        print(f"[{time.time() - T0:4.0f}s] {form}: loss {d['loss'].mean():.4f}  five right {100 * d['exact'].mean():.1f}%  fit {ch.report}", flush=True)


def interval(d, games, k, n=2000, seed=0):
    rng = np.random.default_rng(seed); ug, inv = np.unique(games, return_inverse=True)
    S = np.bincount(inv, weights=d * k, minlength=len(ug)); M = np.bincount(inv, weights=k.astype(float), minlength=len(ug))
    pick = rng.integers(0, len(ug), size=(n, len(ug))); m = S[pick].sum(1) / np.maximum(M[pick].sum(1), 1)
    return np.quantile(m, [0.05, 0.95])


BUCKETS = ["one missing, four start", "one missing, another benched", "two or more missing", "all there, one benched (had started)",
           "all there, 2+ benched (had started)", "all there, a first start", "unchanged"]


def summary(ref="base", only=None):
    """Every form written so far (or those in ``only``) against the form ``ref``."""
    base = dict(np.load(OUT / f"form_{ref}.npz", allow_pickle=True)); g = base["game"]
    forms = sorted(p.stem[5:] for p in OUT.glob("form_*.npz")) if not only else list(only)
    forms = [ref] + [f for f in forms if f != ref]
    print(f"{'form':58s} {'all':>7s} {'missing':>8s} {'changed':>8s} {'unch.':>7s} {'5 right':>8s} {'1st ch.':>8s} | vs base, all            missing")
    for f in forms:
        d = dict(np.load(OUT / f"form_{f}.npz", allow_pickle=True)); assert (d["game"] == g).all()
        L, grp = d["loss"], d["group"]; fc = d["first"]; ok = ~np.isnan(fc)
        line = (f"{f[:58]:58s} {L.mean():7.4f} {L[grp == 0].mean():8.4f} {L[grp == 1].mean():8.4f} {L[grp == 2].mean():7.4f} {100 * d['exact'].mean():7.1f}% "
                f"{100 * fc[ok].mean():7.1f}%")
        if f != ref:
            dd = L - base["loss"]; a = interval(dd, g, np.ones(len(dd), bool)); b = interval(dd, g, grp == 0)
            line += f" | {dd.mean():+.4f} [{a[0]:+.4f},{a[1]:+.4f}] {dd[grp == 0].mean():+.4f} [{b[0]:+.4f},{b[1]:+.4f}]"
        print(line)
    print("\nby case: mean loss (n)")
    print(f"{'form':58s} " + " ".join(f"{b[:14]:>14s}" for b in BUCKETS))
    for f in forms:
        d = dict(np.load(OUT / f"form_{f}.npz", allow_pickle=True)); L, bk = d["loss"], d["bucket"]
        print(f"{f[:58]:58s} " + " ".join(f"{L[bk == k].mean():9.3f}({(bk == k).sum():4d})" for k in range(len(BUCKETS))))
    print("\nweights of the candidates")
    for f in forms:
        if f == "base":
            continue
        r = json.loads((OUT / f"form_{f}.json").read_text()); print(f"  {f}: " + ", ".join(f"{k} {v:+.3f}" for k, v in r["weights"].items() if k not in BASE6))


if __name__ == "__main__":
    if sys.argv[1] == "fit":
        fit_forms(sys.argv[2:])
    else:
        summary(*(sys.argv[2:3] or ["base"]), only=sys.argv[3:] or None)

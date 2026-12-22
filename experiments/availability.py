#!/usr/bin/env python3
"""Who was available: a player the box score marks DNP for a reason other than the coach's decision, counted out
(games.rosters, dnp_reason_out), against the rule before, which counted every DNP as the coach's decision.

    availability.py select <form>             fit the form to 2018-19 .. 2022-23 with either rule; score 2023-24
    availability.py confirm <version> [...]   score stored versions on 2024-25 with either rule

<form>: depth_edge (the chart in service from 20 to 22 December 2026) or recent_play. Three scores per form and season: the weights fitted
with the rule before on the openings as that rule counts them (what was reported until now); the same weights on the openings as the
new rule counts them (who could play, corrected); and weights fitted with the new rule on those openings. The second less the first
is measurement; the third less the second is what refitting gains. Intervals: 90%, from resampling games (2000 draws, seed 0).

Kept as the record behind docs/method.md ("Who was available") and docs/depth_chart.pdf. It is not part of the spoke: the package
does not import it and the nightly update does not run it. Run it with the package as it is: python <this script> ... Its forms are named
input by input, so the package of 22 December 2026, which has later inputs, fits them as the package of 21 December did."""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

REPO = str(Path(__file__).resolve().parents[1])
sys.path.insert(0, REPO)
from nba_depth_chart import chart as C  # noqa: E402
from nba_depth_chart.build import Inputs, version_dir  # noqa: E402
from nba_depth_chart.replacement import VACANCY  # noqa: E402

# named input by input, so that a package with later inputs fits the forms of 21 December all the same
FORMS = {"depth_edge": dict(priority=C.CLOCK, vacancy=VACANCY[:6], five=[]), "recent_play": dict(priority=C.CLOCK + C.PLAY, vacancy=VACANCY[:8], five=[])}
CASES = ("a starter of the last game missing", "all five there, five changed", "all five there, unchanged")


def _openings(before: str, seasons, rule: bool) -> list:
    return [o for o in C.openings(Inputs.read(before).walk(rule)[0]) if o.season in seasons]


def walks(before: str, seasons) -> tuple[list, list]:
    """(openings with the rule before, with the new rule) of ``seasons``, in the same order; the two walks at once."""
    with ProcessPoolExecutor(2) as ex:
        out = list(ex.map(_openings, [before] * 2, [seasons] * 2, [False, True]))
    if [o.key for o in out[0]] != [o.key for o in out[1]]:
        raise RuntimeError("the two rules give different openings")
    return out[0], out[1]


def case(o) -> int:
    prev = o.feats[:, C._F["prev_started"]] > 0
    return 0 if prev.sum() < 5 else (2 if o.started[prev].all() else 1)


def interval(d, games, n=2000, seed=0):
    rng = np.random.default_rng(seed); ug, inv = np.unique(games, return_inverse=True); a, m = np.bincount(inv, weights=d), np.bincount(inv)
    pick = rng.integers(0, len(ug), size=(n, len(ug))); return np.quantile(a[pick].sum(1) / m[pick].sum(1), [0.05, 0.95])


def describe(before, after) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(games, case with the new rule, whether the rule changes who could play) of each opening."""
    g = np.array([o.key[0] for o in after]); k = np.array([case(o) for o in after]); moved = np.array([len(a.started) != len(b.started) for a, b in zip(before, after)])
    k0 = np.array([case(o) for o in before])
    print(f"{len(after)} openings; the rule changes who could play in {int(moved.sum())} ({100 * moved.mean():.1f}%)")
    print("  by case, the rule before: " + ", ".join(f"{CASES[c]} {int((k0 == c).sum())}" for c in range(3)))
    print("  by case, the new rule:    " + ", ".join(f"{CASES[c]} {int((k == c).sum())}" for c in range(3)))
    return g, k, moved


def line(name, s, k):
    """Six decimals, so that the documents round once."""
    return f"  {name:44s} loss {s['loss'].mean():.6f}   five right {100 * s['exact'].mean():.4f}%   by case " + "  ".join(f"{s['loss'][k == c].mean():.6f}" for c in range(3))


def select(form: str) -> None:
    before, after = walks("2024-07-01", range(2019, 2025)); fit = [o for o in before if o.season <= 2023], [o for o in after if o.season <= 2023]
    old, new = (C.fit(f, **FORMS[form]) for f in fit); print(f"fitted to 2018-19 .. 2022-23: {old.report}, {new.report}")
    before, after = [o for o in before if o.season == 2024], [o for o in after if o.season == 2024]; print(f"\n2023-24, form {form}:"); g, k, moved = describe(before, after)
    A, B, D = C.score(old, before), C.score(old, after), C.score(new, after); lo, hi = interval(D["loss"] - B["loss"], g)
    print(line("weights before, openings as counted before", A, k)); print(line("weights before, who could play corrected", B, k)); print(line("refitted, who could play corrected", D, k))
    print(f"  refitted less weights before: {np.mean(D['loss'] - B['loss']):+.6f} [{lo:+.6f}, {hi:+.6f}]")
    print(f"  in the {int(moved.sum())} openings the rule changes: {A['loss'][moved].mean():.3f}, {B['loss'][moved].mean():.3f}, {D['loss'][moved].mean():.3f}")
    names = C.PRIORITY + VACANCY + C.PAIR; a, b = (np.concatenate([c.priority, c.vacancy, c.pair]) for c in (old, new))
    print("  weights that move most: " + ", ".join(f"{names[q]} {a[q]:+.2f} -> {b[q]:+.2f}" for q in np.argsort(-np.abs(b - a))[:8]))


def confirm(*versions: str) -> None:
    before, after = walks("2025-07-01", {2025}); print("2024-25:"); g, k, moved = describe(before, after)
    charts = {v: C.Chart.load(version_dir(v) / "chart.json") for v in versions}; own, fixed = {}, {}
    for v, c in charts.items():
        own[v] = C.score(c, after if c.dnp_reason_out else before); fixed[v] = C.score(c, after)
        print(f"\n{v} (dnp_reason_out {str(c.dnp_reason_out).lower()})")
        print(line("on the openings as its own rule counts them", own[v], k)); print(line("who could play corrected", fixed[v], k))
        print(f"    in the {int(moved.sum())} openings the rule changes: {own[v]['loss'][moved].mean():.3f}, corrected {fixed[v]['loss'][moved].mean():.3f}")
    print("\nwho could play corrected: b less a, loss and five right (points)")
    for i, a in enumerate(versions):
        for b in versions[i + 1:]:
            d, e = fixed[b]["loss"] - fixed[a]["loss"], fixed[b]["exact"] - fixed[a]["exact"]; lo, hi = interval(d, g); el, eh = interval(e, g)
            print(f"  {b} less {a}: {d.mean():+.6f} [{lo:+.6f}, {hi:+.6f}]   five right {100 * e.mean():+.4f} [{100 * el:+.4f}, {100 * eh:+.4f}]   by case "
                  + "  ".join(f"{d[k == c].mean():+.6f}" for c in range(3)))


if __name__ == "__main__":
    {"select": select, "confirm": confirm}[sys.argv[1]](*sys.argv[2:])

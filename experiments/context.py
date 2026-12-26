"""Idea 3 of docs/literature_ideas.md: context effects for who starts.

The chart in service (M0) with inputs added in which every other available player shifts a player's score, weighted by how close
their listed positions are (the walk's step, exp(-0.7) a position apart). Forms K1, K2, K3 add the first two, five and seven of
CONTEXT as vacancy inputs. The rule is the log's, written down before scoring.

    python experiments/context.py choose K1     # fitted to 2018-19 .. 2022-23, scored on 2023-24 (walks only to 1 July 2024)
    python experiments/context.py rule          # the rule on 2023-24, against M0 of experiments/stacking.py's members
    python experiments/context.py confirm K2    # the chosen form only: fitted to 2018-19 .. 2023-24, scored on 2024-25

Read-only on the hub and the repository; reads stacking_members.pkl from, and writes to, DEPTH_CHART_SCRATCH."""
import json
import os
import pickle
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))         # this repository's package
SCRATCH = Path(os.environ.get("DEPTH_CHART_SCRATCH", tempfile.gettempdir()))
from nba_depth_chart import chart as C  # noqa: E402
from nba_depth_chart.build import Inputs, version_dir  # noqa: E402
from nba_depth_chart.history import NEAR_STEP  # noqa: E402

t0 = time.time(); F = C._F
log = lambda *a: print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)  # noqa: E731
CONTEXT = ["near_starts", "near_starts_x_own", "near_minutes", "near_minutes_x_own", "ahead_near", "roster_minutes_x_own", "roster_starts_x_own"]
FORMS = {"K1": 2, "K2": 5, "K3": 7}
ORDER = ["K1", "K2", "K3"]


def context(feats, roles):
    """(n, len(CONTEXT)) over the opening's available players."""
    r = np.clip(feats[:, F["start_long"]], 0.0, 1.0); m = feats[:, F["minutes_long"]] / 48.0; pos = np.argmax(roles[:, :5], 1)
    c = np.exp(-NEAR_STEP * np.abs(pos[:, None] - pos[None, :])); np.fill_diagonal(c, 0.0)
    ns, nm = c @ r, c @ m; ahead = (c * (r[None, :] > r[:, None])).sum(1)
    return np.stack([ns, ns * r, nm, nm * m, ahead, m * (m.sum() - m), r * (r.sum() - r)], axis=1)


def fitted(form, cut, until):
    k = C.Chart.load(version_dir("2026-12-22_last_game") / "chart.json").constants
    rows, _ = Inputs.read(until).walk(True, k); ops = C.openings(rows, k); log("walk and openings", len(ops))
    base = list(C.VACANCY); C.VACANCY = base + CONTEXT                  # the experiment's inputs, after the chart's own
    for o in ops:
        o.vacancy = np.concatenate([o.vacancy, context(o.feats, o.roles)], axis=1)
    tr = [o for o in ops if o.season <= cut]; te = [o for o in ops if o.season == cut + 1]
    ch = C.fit(tr, vacancy=base + CONTEXT[:FORMS[form]], constants=k, maxiter=20000); sc = C.score(ch, te)
    out = dict(form=form, cut=cut, keys=[o.key for o in te], loss=sc["loss"], exact=sc["exact"], report=ch.report,
               weights=dict(zip(CONTEXT[:FORMS[form]], ch.vacancy[len(base):len(base) + FORMS[form]].round(4).tolist())))
    log(form, "fitted to", cut, ch.report, "; next season log loss", round(float(sc["loss"].mean()), 4), out["weights"])
    return out


def interval(d, games, n=2000, seed=0):
    at = {g: q for q, g in enumerate(dict.fromkeys(games))}; g = np.array([at[x] for x in games]); S, N = np.bincount(g, d), np.bincount(g)
    rng = np.random.default_rng(seed); ms = [S[i].sum() / N[i].sum() for i in (rng.integers(0, len(S), len(S)) for _ in range(n))]
    return [round(float(np.quantile(ms, 0.05)), 4), round(float(np.quantile(ms, 0.95)), 4)]


def against_m0(res):
    """The form's per-game difference from M0 of the members fitted to the same cut, overall and by whether who can play changed."""
    d = pickle.loads((SCRATCH / "stacking_members.pkl").read_bytes()); cut = res["cut"]; q = d["places"][cut]
    keys = [d["keys"][i] for i in q]; assert keys == res["keys"], "the openings differ from the members'"
    base = np.array([-l[t] for l, t in zip(d["lp"][("M0", cut)], d["y"][("M0", cut)])]); ch = d["changed"][q]
    m0_exact = np.array([int(np.argmax(l)) == t for l, t in zip(d["lp"][("M0", cut)], d["y"][("M0", cut)])], float)
    diff = res["loss"] - base; games = [k[0] for k in keys]

    def sub(m):
        return dict(n=int(m.sum()), diff=round(float(diff[m].mean()), 4), interval_90=interval(diff[m], [g for g, c in zip(games, m) if c]))
    return dict(form=res["form"], log_loss=round(float(res["loss"].mean()), 4), m0_log_loss=round(float(base.mean()), 4),
                five_right=round(float(res["exact"].mean()), 4), m0_five_right=round(float(m0_exact.mean()), 4), weights=res["weights"],
                minus_M0=sub(np.ones(len(diff), bool)), changed=sub(ch), unchanged=sub(~ch))


def main():
    cmd = sys.argv[1]
    if cmd == "choose":
        form = sys.argv[2]; res = fitted(form, 2023, "2024-07-01")
        (SCRATCH / f"context_{form}_2023.pkl").write_bytes(pickle.dumps(res))
    elif cmd == "rule":
        out = {f: against_m0(pickle.loads((SCRATCH / f"context_{f}_2023.pkl").read_bytes())) for f in ORDER}
        for f in ORDER:
            log("2023-24", json.dumps(out[f]))
        passing = [f for f in ORDER if out[f]["minus_M0"]["interval_90"][1] < 0]
        best = min(passing, key=lambda f: out[f]["minus_M0"]["diff"]) if passing else None
        chosen = next(f for f in ORDER if f in passing and out[f]["minus_M0"]["diff"] <= out[best]["minus_M0"]["diff"] + 0.001) if best else None
        out["rule"] = dict(passing=passing, best=best, chosen=chosen); log(json.dumps(out["rule"]))
        (SCRATCH / "context_choice.json").write_text(json.dumps(out, indent=1))
    elif cmd == "confirm":
        form = sys.argv[2]; choice = json.loads((SCRATCH / "context_choice.json").read_text())["rule"]["chosen"]
        assert form == choice, f"only the chosen form ({choice}) is scored on 2024-25"
        res = against_m0(fitted(form, 2024, "2025-07-01")); res["kept"] = res["minus_M0"]["interval_90"][1] < 0
        log("2024-25", json.dumps(res)); (SCRATCH / "context_confirm.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

"""Idea 10: several fits of the chart's pair network (N2, pair_net) from different seeds, averaged (deep ensembles).

Each member is N2 exactly as idea 7 fits it (experiments/neural_energy.py: from M0's fit, lambda 1e-2, at most 3,000 steps of
L-BFGS-B), its networks drawn with its own seed; seed 0 is idea 7's own fit, not refitted. Two ways to average the members:

    EP  the chances:   P(F | A) = mean over members of P_s(F | A)                     (deep ensembles)
    EU  the energies:  P(F | A) proportional to exp(mean over members of u_s(F))      (a geometric mean of the chances)

The rule, written before the fits, is in docs/literature_ideas.md section 10.

    python experiments/seed_ensemble.py check            # one member: EP and EU equal the member's own scores
    python experiments/seed_ensemble.py fit 1 2023       # the member with seed 1 fitted to <= 2022-23 (seeds 1-4; cut 2023 or 2024)
    python experiments/seed_ensemble.py rule             # EP and EU on 2023-24 against N2 (seed 0)
    python experiments/seed_ensemble.py confirm EP       # only the form the rule sends: members fitted to <= 2023-24, scored on 2024-25

Read-only on the hub and the repository; reads DEPTH_CHART_SCRATCH/neural (idea 7) and writes DEPTH_CHART_SCRATCH/ensemble."""
import json
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import neural_energy as NE  # noqa: E402
from boosted_pairs import against  # noqa: E402
from context import SCRATCH, against_m0, log  # noqa: E402

IN, OUT = SCRATCH / "neural", SCRATCH / "ensemble"
SEEDS = [0, 1, 2, 3, 4]
FORMS = ["EP", "EU"]
LAMBDA = 1e-2


def member(seed, cut):
    if seed == 0:
        r = pickle.loads((IN / {2023: "choose_N2.pkl", 2024: "confirm_N2.pkl"}[cut]).read_bytes())
    else:
        r = pickle.loads((OUT / f"n2_s{seed}_{cut}.pkl").read_bytes())
    assert r["cut"] == cut and r["form"] == "N2" and r["lam"] == LAMBDA
    return r


def ensemble(cut, seeds):
    """Per opening of the next season, in neural_energy.order: each form's log loss and whether its most likely five is right."""
    ms = [member(s, cut) for s in seeds]; mu, sd, sh = ms[0]["mu"], ms[0]["sd"], ms[0]["shapes"]
    assert all(np.array_equal(m["mu"], mu) and np.array_equal(m["sd"], sd) for m in ms), "the members' scaling differs"
    d = pickle.loads((IN / "ops.pkl").read_bytes()); te = [o for o in d["ops"] if o.season == cut + 1]
    m0 = pickle.loads((IN / f"m0_{cut}.pkl").read_bytes()); D = NE.Data(te, m0.opponent_mean, mu, sd)
    ts = [NE.unpack(m["theta"], sh) for m in ms]; out = {f: ([], []) for f in FORMS}
    for Z, X, K, y, Hn, Pr in NE.batches(D):
        U = np.stack([NE.forward(t, Z, X, K, Hn, Pr, False)[0].astype(np.float64) for t in ts]); k = np.arange(len(y))
        top = U.max(2, keepdims=True); lp = U - top - np.log(np.exp(U - top).sum(2, keepdims=True))          # (members, openings, fives)
        a = lp.max(0); ep = a + np.log(np.exp(lp - a).mean(0))
        ub = U.mean(0); tb = ub.max(1, keepdims=True); eu = ub - tb - np.log(np.exp(ub - tb).sum(1, keepdims=True))
        for f, L in (("EP", ep), ("EU", eu)):
            out[f][0].append(-L[k, y]); out[f][1].append((L.argmax(1) == y).astype(float))
    q = NE.order(te); res = {}
    for f in FORMS:
        loss, exact = np.empty(len(te)), np.empty(len(te)); loss[q], exact[q] = np.concatenate(out[f][0]), np.concatenate(out[f][1])
        res[f] = dict(form=f, cut=cut, keys=[o.key for o in te], loss=loss, exact=exact, weights=dict(seeds=list(seeds)))
    return res, ms


def main():
    cmd = sys.argv[1]; OUT.mkdir(parents=True, exist_ok=True)
    if cmd == "check":
        res, ms = ensemble(2023, [0])
        for f in FORMS:
            log(f, "one member against its own: loss", f"{abs(res[f]['loss'] - ms[0]['loss']).max():.1e}", "five right", f"{abs(res[f]['exact'] - ms[0]['exact']).max():.0f}")
    elif cmd == "fit":
        seed, cut = int(sys.argv[2]), int(sys.argv[3]); assert seed in SEEDS[1:] and cut in (2023, 2024)
        r = NE.fit_form("N2", LAMBDA, cut, seed=seed); r["seed"] = seed; (OUT / f"n2_s{seed}_{cut}.pkl").write_bytes(pickle.dumps(r))
    elif cmd == "rule":
        res, ms = ensemble(2023, SEEDS); n2 = ms[0]; out = {}
        out["members"] = {s: dict(log_loss=round(float(m["loss"].mean()), 4), minus_N2=against(m, n2), steps=m["report"]["steps"],
                                  converged=m["report"]["converged"]) for s, m in zip(SEEDS, ms)}
        log("2023-24 members", json.dumps(out["members"]))
        for f in FORMS:
            out[f] = against_m0(res[f]); out[f]["minus_N2"] = against(res[f], n2); log("2023-24", f, json.dumps(out[f]))
        passing = [f for f in FORMS if out[f]["minus_N2"]["interval_90"][1] < 0]
        best = min(passing, key=lambda f: out[f]["log_loss"]) if passing else None
        chosen = next(f for f in FORMS if f in passing and out[f]["log_loss"] <= out[best]["log_loss"] + 0.001) if best else None
        out["rule"] = dict(passing=passing, best=best, chosen=chosen); log(json.dumps(out["rule"])); (OUT / "choice.json").write_text(json.dumps(out, indent=1))
    elif cmd == "confirm":
        form = sys.argv[2]; chosen = json.loads((OUT / "choice.json").read_text())["rule"]["chosen"]
        assert form == chosen, f"only the form the rule sends ({chosen}) is scored on 2024-25"
        res, ms = ensemble(2024, SEEDS); n2 = ms[0]; r = against_m0(res[form]); r["minus_N2"] = against(res[form], n2)
        r["members"] = {s: dict(log_loss=round(float(m["loss"].mean()), 4), minus_N2=against(m, n2), steps=m["report"]["steps"]) for s, m in zip(SEEDS, ms)}
        r["kept"] = r["minus_N2"]["interval_90"][1] < 0; log("2024-25", json.dumps(r)); (OUT / "confirm.json").write_text(json.dumps(r, indent=1))


if __name__ == "__main__":
    main()

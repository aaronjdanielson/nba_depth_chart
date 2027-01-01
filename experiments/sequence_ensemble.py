"""Idea 12b: five window fits averaged (WE) against idea 10's average of five N2 fits (EP). The rule is in docs/literature_ideas.md, 12b.

Member s is idea 12's window W fitted from idea 10's N2 member s, its window weights drawn with seed s; member 0 is idea 12's own W fit.
WE averages the members' chances of every five, as EP does.

    python experiments/sequence_ensemble.py check          # the three checks of the rule
    python experiments/sequence_ensemble.py fit 1 2023     # member 1 fitted to <= 2022-23 (2023) or <= 2023-24 (2024); scores nothing
    python experiments/sequence_ensemble.py rule           # WE on 2023-24 against EP
    python experiments/sequence_ensemble.py confirm        # WE on 2024-25 against EP, only if the rule passed

Read-only on the hub and the repository; reads DEPTH_CHART_SCRATCH/neural (idea 7), ensemble (idea 10) and sequence (idea 12), and writes
DEPTH_CHART_SCRATCH/sequence_ens. TORCH_THREADS sets PyTorch's threads (default 1)."""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parent))
import seed_ensemble as SE  # noqa: E402
import sequence_encoder as SQ  # noqa: E402
from boosted_pairs import against  # noqa: E402
from context import SCRATCH, against_m0, interval, log  # noqa: E402

OUT = SCRATCH / "sequence_ens"
SEEDS, FORM, LAM_E = [0, 1, 2, 3, 4], "W", 1e-2


def path(seed, cut):
    return SQ.OUT / f"W_{cut}.pkl" if seed == 0 else OUT / f"w_s{seed}_{cut}.pkl"


def start(seed, cut):
    """Member ``seed``'s starting point: idea 10's N2 member, with the window's new weights (U drawn with ``seed``, Pe and f zero)."""
    r = SE.member(seed, cut); sh, th = SQ.start(FORM, r, seed)
    return r, sh, th


def fit(seed, cut):
    r, sh, th = start(seed, cut); tr, te, Btr, _ = SQ.data(cut, r); log("member", seed, cut, "fitting", len(tr), "openings")
    res = minimize(SQ.objective, th, args=(FORM, sh, Btr, len(tr), LAM_E), jac=True, method="L-BFGS-B",
                   options=dict(maxiter=SQ.MAXITER, ftol=1e-13, gtol=1e-8))
    report = dict(n_openings=len(tr), mean_loss=float(res.fun), converged=bool(res.success), steps=int(res.nit), message=str(res.message),
                  lam=SQ.LAMBDA, lam_e=LAM_E, seed=seed)
    log("member", seed, cut, report)
    path(seed, cut).write_bytes(pickle.dumps(dict(form=FORM, seed=seed, cut=cut, theta=res.x, shapes=sh, report=report, keys=[o.key for o in te])))


def averaged(cut, seeds):
    """WE of the members ``seeds`` fitted to ``cut``: per opening of the next season, its log loss and whether its likeliest five started."""
    ms = [pickle.loads(path(s, cut).read_bytes()) for s in seeds]; assert all(m["cut"] == cut for m in ms)
    _, te, _, Bte = SQ.data(cut, SE.member(0, cut), train=False); assert all(m["keys"] == [o.key for o in te] for m in ms if "keys" in m)
    ts = [SQ.unpack(torch.tensor(m["theta"], dtype=SQ.T), m["shapes"]) for m in ms]; loss, right = [], []
    with torch.no_grad():
        for Z, X, K, y, Hn, Pr, S, i, j, M in Bte:
            U = torch.stack([SQ.energy(FORM, t, Z, X, K, Hn, Pr, S, i, j, M) for t in ts])          # (members, openings, fives)
            lp = U - torch.logsumexp(U, 2, keepdim=True); ep = torch.logsumexp(lp, 0) - np.log(len(ts))
            loss.append((-ep.gather(1, y[:, None])[:, 0]).numpy()); right.append((ep.argmax(1) == y).double().numpy())
    return dict(form="WE", cut=cut, keys=[o.key for o in te], loss=SQ.placed(np.concatenate(loss), te), exact=SQ.placed(np.concatenate(right), te),
                weights=dict(seeds=list(seeds), lam_e=LAM_E), reports=[m["report"] for m in ms])


def by_change(res, ref):
    """res against ref, split by whether the five changed (idea 6's flag, as against_m0)."""
    d = pickle.loads((SCRATCH / "stacking_members.pkl").read_bytes()); ch = d["changed"][d["places"][res["cut"]]]
    assert res["keys"] == ref["keys"]; diff = res["loss"] - ref["loss"]; games = [k[0] for k in res["keys"]]
    return {name: dict(n=int(m.sum()), diff=round(float(diff[m].mean()), 4), interval_90=interval(diff[m], [g for g, c in zip(games, m) if c]))
            for name, m in (("changed", ch), ("unchanged", ~ch))}


def score(cut):
    we = averaged(cut, SEEDS); ep = SE.ensemble(cut, SEEDS)[0]["EP"]; w = pickle.loads(path(0, cut).read_bytes()); n2 = SQ.n2(cut)
    out = dict(WE=against_m0(we), EP=against_m0(ep))
    out["WE"].update(minus_EP=against(we, ep), minus_EP_by_change=by_change(we, ep), minus_W=against(we, w), minus_N2=against(we, n2),
                     reports=we["reports"])
    out["EP"]["minus_N2"] = against(ep, n2); out["W"] = dict(log_loss=round(float(w["loss"].mean()), 4), five_right=round(float(w["exact"].mean()), 4))
    return out


def check():
    w = pickle.loads(path(0, 2023).read_bytes()); one = averaged(2023, [0])
    log("1. WE from member 0 alone against idea 12's W on 2023-24: largest difference", f"{np.abs(one['loss'] - w['loss']).max():.1e}",
        "five right", f"{np.abs(one['exact'] - w['exact']).max():.0f}")
    for s in SEEDS[1:]:
        r, sh, th = start(s, 2023); _, te, _, Bte = SQ.data(2023, r, train=False); a, _ = SQ.losses(th, FORM, sh, Bte)
        assert r["keys"] == [o.key for o in te]
        log(f"2. member {s} at its start against N2 member {s} on 2023-24: largest difference", f"{np.abs(SQ.placed(a, te) - r['loss']).max():.1e}")
    ep = SE.ensemble(2023, SEEDS)[0]["EP"]; log("3. EP on 2023-24 recomputed", round(float(ep["loss"].mean()), 4), "(idea 10: 0.8437)")


def main():
    cmd = sys.argv[1]; OUT.mkdir(parents=True, exist_ok=True)
    if cmd == "check":
        check()
    elif cmd == "fit":
        seed, cut = int(sys.argv[2]), int(sys.argv[3]); assert seed in SEEDS[1:] and cut in (2023, 2024); fit(seed, cut)
    elif cmd == "rule":
        out = score(2023); out["rule"] = dict(passes=out["WE"]["minus_EP"]["interval_90"][1] < 0)
        log("2023-24", json.dumps(out)); (OUT / "choice.json").write_text(json.dumps(out, indent=1))
    elif cmd == "confirm":
        assert json.loads((OUT / "choice.json").read_text())["rule"]["passes"], "WE is scored on 2024-25 only if it passed on 2023-24"
        out = score(2024); out["kept"] = out["WE"]["minus_EP"]["interval_90"][1] < 0
        log("2024-25", json.dumps(out)); (OUT / "confirm.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

"""Idea 9: gradient-boosted trees as the chart's pair energy. A check of whether pair_net's gain is the interactions or the network.

P(F | available) is proportional to exp u(F), with

    u(F) = a fixed energy + sum over the five's ten pairs of h(z_ij),     h = a sum of regression trees,

z_ij = [x_i + x_j, x_i * x_j, pair_ij]: exactly what N2's pair network sees (x standardized on the fit's seasons, as
experiments/neural_energy.py). The fixed energy is M0's (T1: trees in place of the networks) or N2's (T2: trees on top of it).

Newton boosting of the exact likelihood over every five: for a pair the gradient of the loss is P(both start) - 1[both
started], the Hessian is taken as its diagonal P(1 - P). Trees of depth 3, step 0.1, leaf ridge 1, at least 5 of Hessian on
each side of a split, each input cut into at most 32 bins at quantiles of the fit's pairs. The rule, written before scoring, is
in docs/literature_ideas.md section 9.

    python experiments/boosted_pairs.py n2              # N2 fitted to <= 2021-22 (lambda 1e-2): T2's fixed energy in the inner fit
    python experiments/boosted_pairs.py check           # the pair gradient against finite differences; zero rounds give the fixed energy
    python experiments/boosted_pairs.py time T1         # seconds a round, on the inner fit (no score is read)
    python experiments/boosted_pairs.py inner T1        # fitted to <= 2021-22: the 2022-23 log loss after every round, and the best count
    python experiments/boosted_pairs.py choose T1       # fitted to <= 2022-23 for that count, scored on 2023-24
    python experiments/boosted_pairs.py rule            # the rule on 2023-24
    python experiments/boosted_pairs.py confirm T2      # only a form the rule sends: fitted to <= 2023-24, scored on 2024-25 against N2

Combined forms (section 9b; the rule written before their fits): the trees and the energy fitted in turns, trees on the energy
held fixed, then the energy refitted (L-BFGS-B, at most REFIT_STEPS) with the trees held fixed, for at most CYCLES cycles.

    L   M0's linear energy and trees          J   N2's networks and linear energy and trees

    python experiments/boosted_pairs.py check2          # the refit's gradient with the trees held fixed, against finite differences
    python experiments/boosted_pairs.py inner2 J        # fitted to <= 2021-22: each cycle's count of rounds and the count of cycles, on 2022-23
    python experiments/boosted_pairs.py choose2 J       # fitted to <= 2022-23 with that schedule, scored on 2023-24
    python experiments/boosted_pairs.py rule2           # T2, L, J on 2023-24 against N2
    python experiments/boosted_pairs.py confirm2 J      # only the form rule2 sends: fitted to <= 2023-24, scored once on 2024-25

Read-only on the hub and the repository; reads DEPTH_CHART_SCRATCH/neural (idea 7) and writes DEPTH_CHART_SCRATCH/boosted."""
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import neural_energy as NE  # noqa: E402
from context import SCRATCH, against_m0, interval, log  # noqa: E402

IN, OUT = SCRATCH / "neural", SCRATCH / "boosted"
FORMS = ["T1", "T2"]
DEPTH, STEP, LEAF_RIDGE, MIN_HESS, BINS = 3, 0.1, 1.0, 5.0, 32
ROUNDS = int(__import__("os").environ.get("BOOST_ROUNDS", "1000"))
COMBINED = {"L": "T1", "J": "T2"}               # a combined form: its starting energy (M0's, N2's)
CHOICES = ["T2", "L", "J"]                       # rule2's forms, simplest first
CYCLES, CYCLE_ROUNDS, REFIT_STEPS, N2_LAMBDA = 3, 300, 500, 1e-2


def base_theta(form, cut):
    """(theta, shapes, mu, sd, M0) of the fixed energy fitted to seasons <= cut; mu, sd None for M0's (the data's own)."""
    m0 = pickle.loads((IN / f"m0_{cut}.pkl").read_bytes())
    if form == "T1":
        sh = NE.shapes({}, len(m0.priority) + len(m0.vacancy) + len(m0.opponent), len(m0.pair) + len(m0.five), 0)
        return np.r_[m0.priority, m0.vacancy, m0.opponent, m0.pair, m0.five], sh, None, None, m0
    path = {2022: OUT / "n2_2022.pkl", 2023: IN / "choose_N2.pkl", 2024: IN / "confirm_N2.pkl"}[cut]
    r = pickle.loads(path.read_bytes()); assert r["cut"] == cut and r["form"] == "N2"
    return r["theta"], r["shapes"], r["mu"], r["sd"], m0


class Pairs:
    """Every opening's pairs of available players: the fixed energy of every five, the pair inputs cut into bins."""

    def __init__(self, data, theta, sh, edges=None):
        self.n = data.n; self.groups = []; Q_all = []; a = 0
        for Z, X, K, y, Hn, Pr in data.groups:
            i, j, M = NE.incidence(Z.shape[1])
            Q = np.concatenate([Hn[:, i] + Hn[:, j], Hn[:, i] * Hn[:, j], Pr], -1).astype(np.float32)
            P = len(i); self.groups.append(dict(M=M.astype(np.float64), y=y, rows=slice(a, a + len(y) * P), P=P))
            Q_all.append(Q.reshape(-1, Q.shape[-1])); a += len(y) * P
        self.energy(data, theta, sh)
        Q = np.concatenate(Q_all); self.R, self.F = Q.shape
        if edges is None:
            rng = np.random.default_rng(0); S = Q[rng.choice(self.R, min(self.R, 300_000), replace=False)]
            edges = [np.unique(np.quantile(S[:, f], np.linspace(0, 1, BINS + 1)[1:-1])) for f in range(self.F)]
        self.edges = edges
        self.bins = np.stack([np.searchsorted(edges[f], Q[:, f], side="right").astype(np.uint8) for f in range(self.F)])
        self.h = np.zeros(self.R)

    def energy(self, data, theta, sh):
        """Set every five's fixed energy to that of theta."""
        t = NE.unpack(theta, sh)
        for G, (Z, X, K, y, Hn, Pr) in zip(self.groups, data.groups):
            b = max(1, NE.CELLS // len(Z))
            G["u"] = np.concatenate([NE.forward(t, Z, X[s:s + b], K[s:s + b], Hn[s:s + b], Pr[s:s + b], False)[0] for s in range(0, len(y), b)]).astype(np.float64)

    def offsets(self):
        """Per group, every five's sum of the trees over its ten pairs: (openings, fives)."""
        return [self.h[G["rows"]].reshape(len(G["y"]), G["P"]) @ G["M"].T for G in self.groups]

    def step(self, want_grad=True):
        """(the summed loss; per pair the gradient and the Hessian's diagonal; per opening the loss and whether the top five is right)"""
        tot = 0.0; g = np.empty(self.R) if want_grad else None; hs = np.empty(self.R) if want_grad else None; loss, right = [], []
        for G in self.groups:
            y, M, P = G["y"], G["M"], G["P"]; H = self.h[G["rows"]].reshape(len(y), P); u = G["u"] + H @ M.T
            top = u.max(1, keepdims=True); e = np.exp(u - top); s = e.sum(1, keepdims=True); k = np.arange(len(y))
            l = top[:, 0] + np.log(s[:, 0]) - u[k, y]; tot += float(l.sum()); loss.append(l); right.append((u.argmax(1) == y).astype(float))
            if want_grad:
                m = (e / s) @ M; g[G["rows"]] = (m - M[y]).ravel(); hs[G["rows"]] = np.maximum(m * (1 - m), 1e-9).ravel()
        return tot, g, hs, np.concatenate(loss), np.concatenate(right)


def grow(bins, g, h):
    """One tree of depth DEPTH on the binned inputs (F, R): its splits per level and its leaf values (with the step)."""
    R = bins.shape[1]; node = np.zeros(R, np.int64); feats, cuts = [], []
    for level in range(DEPTH):
        nn = 2 ** level; best = np.zeros(nn); bf = np.zeros(nn, np.int64); bc = np.full(nn, BINS, np.int64)
        for f in range(bins.shape[0]):
            idx = node * BINS + bins[f]
            Gs = np.bincount(idx, g, nn * BINS).reshape(nn, BINS); Hs = np.bincount(idx, h, nn * BINS).reshape(nn, BINS)
            GL, HL = np.cumsum(Gs, 1)[:, :-1], np.cumsum(Hs, 1)[:, :-1]; GT, HT = Gs.sum(1, keepdims=True), Hs.sum(1, keepdims=True)
            GR, HR = GT - GL, HT - HL
            gain = GL ** 2 / (HL + LEAF_RIDGE) + GR ** 2 / (HR + LEAF_RIDGE) - GT ** 2 / (HT + LEAF_RIDGE)
            gain[(HL < MIN_HESS) | (HR < MIN_HESS)] = -np.inf; c = gain.argmax(1); v = gain[np.arange(nn), c]
            better = v > best; best[better], bf[better], bc[better] = v[better], f, c[better]
        feats.append(bf); cuts.append(bc); node = 2 * node + (bins[bf[node], np.arange(R)] > bc[node])
    G = np.bincount(node, g, 2 ** DEPTH); H = np.bincount(node, h, 2 ** DEPTH)
    return dict(feats=feats, cuts=cuts, leaf=-STEP * G / (H + LEAF_RIDGE))


def apply(tree, bins):
    node = np.zeros(bins.shape[1], np.int64); r = np.arange(bins.shape[1])
    for bf, bc in zip(tree["feats"], tree["cuts"]):
        node = 2 * node + (bins[bf[node], r] > bc[node])
    return tree["leaf"][node]


def setup(form, cut):
    d = pickle.loads((IN / "ops.pkl").read_bytes()); ops = d["ops"]
    tr = [o for o in ops if o.season <= cut]; te = [o for o in ops if o.season == cut + 1]
    theta, sh, mu, sd, m0 = base_theta(form, cut); mean = m0.opponent_mean
    Dtr = NE.Data(tr, mean, mu, sd); Dte = NE.Data(te, mean, Dtr.mu, Dtr.sd)
    if mu is not None:
        assert np.allclose(mu, np.concatenate([NE.Data.net_inputs(o) for o in tr]).mean(0)), "N2's scaling is not the fit's"
    ptr = Pairs(Dtr, theta, sh); pte = Pairs(Dte, theta, sh, ptr.edges)
    return tr, te, ptr, pte, (Dtr, Dte, theta, sh)


def boost(form, cut, rounds, curve=False):
    """Trees fitted to seasons <= cut; with curve, the next season's log loss after every round (the inner fit only)."""
    tr, te, ptr, pte, _ = setup(form, cut); qte = NE.order(te)
    f0, *_ = ptr.step(False); _, _, _, l0, _ = pte.step(False); log(form, cut, "fixed energy: fit", round(f0 / ptr.n, 5), "next season", round(float(l0.mean()), 4) if curve or rounds == 0 else "(not read)")
    out = [float(l0.mean())] if curve else None; trees = []; t0 = time.time()
    for k in range(rounds):
        f, g, h, _, _ = ptr.step(); tree = grow(ptr.bins, g, h); trees.append(tree)
        ptr.h += apply(tree, ptr.bins); pte.h += apply(tree, pte.bins)
        if curve:
            out.append(float(pte.step(False)[3].mean()))
        if k % 20 == 0 or k == rounds - 1:
            log(form, cut, "round", k + 1, "fit", round(f / ptr.n, 5), "next" if curve else "", round(out[-1], 5) if curve else "", f"{(time.time() - t0) / (k + 1):.1f} s a round")
    f, *_ = ptr.step(False); _, _, _, a, b = pte.step(False); loss, exact = np.empty(len(te)), np.empty(len(te)); loss[qte], exact[qte] = a, b
    report = dict(n_openings=ptr.n, pairs=ptr.R, inputs=ptr.F, rounds=rounds, fit_loss_start=f0 / ptr.n, fit_loss=f / ptr.n,
                  depth=DEPTH, step=STEP, leaf_ridge=LEAF_RIDGE, min_hess=MIN_HESS, bins=BINS)
    return dict(form=form, cut=cut, keys=[o.key for o in te], loss=loss, exact=exact, report=report, weights=dict(rounds=rounds), curve=out, trees=trees)


def objective_off(theta, data, sh, lam, offs):
    """neural_energy.objective with every five's energy shifted by the trees' sum (held fixed)."""
    t = NE.unpack(theta, sh); tot = 0.0; grad = {n: np.zeros(s) for n, s in sh.items()}
    for (Z, X, K, y, Hn, Pr), O in zip(data.groups, offs):
        b = max(1, NE.CELLS // len(Z))
        for a in range(0, len(y), b):
            s = slice(a, a + b); f = NE.softmax_loss(y[s]); o = O[s]
            _, loss, g = NE.forward(t, Z, X[s], K[s], Hn[s], Pr[s], True, lambda u, f=f, o=o: f(u + o)); tot += loss
            for n in g:
                grad[n] += g[n]
    tot /= data.n; out = []
    for n in sh:
        w = NE.C.RIDGE if n in ("wl", "wc") else lam; tot += 0.5 * w * float((t[n] ** 2).sum()); out.append((grad[n] / data.n + w * t[n]).ravel())
    return tot, np.concatenate(out)


def combined(form, cut, schedule=None):
    """L or J fitted to seasons <= cut in cycles: trees on the energy held fixed, then the energy refitted with the trees held fixed.
    Without schedule (the inner fit) a cycle boosts CYCLE_ROUNDS rounds and keeps the count best on the next season, whose log loss
    is also kept after each cycle; with it, the inner fit's counts and number of cycles, the next season read only at the end."""
    from scipy.optimize import minimize
    tr, te, ptr, pte, (Dtr, Dte, theta, sh) = setup(COMBINED[form], cut); qte = NE.order(te); trees, cycles = [], []
    f0 = ptr.step(False)[0] / ptr.n; log(form, cut, "start: fit", round(f0, 5))
    for c in range(CYCLES if schedule is None else schedule["cycles"]):
        new = []; curve = [float(pte.step(False)[3].mean())] if schedule is None else None; t0 = time.time()
        for k in range(CYCLE_ROUNDS if schedule is None else schedule["rounds"][c]):
            f, g, h, _, _ = ptr.step(); tree = grow(ptr.bins, g, h); new.append(tree); ptr.h += apply(tree, ptr.bins); pte.h += apply(tree, pte.bins)
            if curve is not None:
                curve.append(float(pte.step(False)[3].mean()))
        if curve is not None:
            keep = int(np.argmin(curve))
            for tree in new[keep:]:
                ptr.h -= apply(tree, ptr.bins); pte.h -= apply(tree, pte.bins)
            new = new[:keep]
        trees += new; f1 = ptr.step(False)[0] / ptr.n; t1 = time.time()
        res = minimize(objective_off, theta, args=(Dtr, sh, N2_LAMBDA, ptr.offsets()), jac=True, method="L-BFGS-B",
                       options=dict(maxiter=REFIT_STEPS, ftol=1e-13, gtol=1e-8))
        theta = res.x; ptr.energy(Dtr, theta, sh); pte.energy(Dte, theta, sh); f2 = ptr.step(False)[0] / ptr.n
        cyc = dict(rounds=len(new), fit_after_trees=f1, fit_after_refit=f2, refit_steps=int(res.nit), refit_converged=bool(res.success),
                   minutes_trees=(t1 - t0) / 60, minutes_refit=(time.time() - t1) / 60)
        if curve is not None:
            cyc.update(next_after_trees=curve[len(new)], next_after_refit=float(pte.step(False)[3].mean()))
        cycles.append(cyc); log(form, cut, "cycle", c + 1, json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in cyc.items()}))
    _, _, _, a, b = pte.step(False); loss, exact = np.empty(len(te)), np.empty(len(te)); loss[qte], exact[qte] = a, b
    report = dict(n_openings=ptr.n, pairs=ptr.R, start=COMBINED[form], fit_loss_start=f0, cycles=cycles, depth=DEPTH, step=STEP, leaf_ridge=LEAF_RIDGE,
                  min_hess=MIN_HESS, bins=BINS, refit_steps=REFIT_STEPS, lam=N2_LAMBDA)
    return dict(form=form, cut=cut, keys=[o.key for o in te], loss=loss, exact=exact, report=report,
                weights=dict(rounds=[c["rounds"] for c in cycles]), theta=theta, shapes=sh, trees=trees, edges=ptr.edges)


def against(res, other):
    """res's per-opening difference from another fit's on the same openings (games resampled)."""
    assert res["keys"] == other["keys"]; diff = res["loss"] - other["loss"]
    return dict(n=len(diff), diff=round(float(diff.mean()), 4), interval_90=interval(diff, [k[0] for k in res["keys"]]))


def main():
    cmd = sys.argv[1]; OUT.mkdir(parents=True, exist_ok=True)
    if cmd == "n2":
        r = NE.fit_form("N2", 0.01, 2022); old = json.loads((IN / "inner_N2_0.01.json").read_text())["loss"]
        log("N2 <= 2021-22 again: 2022-23", float(r["loss"].mean()), "idea 7's", old); (OUT / "n2_2022.pkl").write_bytes(pickle.dumps(r))
    elif cmd == "check":
        d = pickle.loads((IN / "ops.pkl").read_bytes()); ops = [o for o in d["ops"] if o.season == 2020][:60]
        m0 = pickle.loads((IN / "m0_2022.pkl").read_bytes()); D = NE.Data(ops, m0.opponent_mean); theta, sh, *_ = base_theta("T1", 2022)
        p = Pairs(D, theta, sh); f0, g, h, l, _ = p.step(); lo, _ = NE.losses(theta, D, sh)
        log("zero rounds against the fixed energy", f"{abs(np.sort(l) - np.sort(lo)).max():.2e}")
        rng = np.random.default_rng(1); p.h = rng.normal(0, 0.3, p.R); f, g, h, *_ = p.step(); worst = 0.0
        for q in rng.choice(p.R, 40, replace=False):
            e = np.zeros(p.R); e[q] = 1e-6; p.h += e; fp = p.step(False)[0]; p.h -= 2 * e; fm = p.step(False)[0]; p.h += e
            worst = max(worst, abs((fp - fm) / 2e-6 - g[q]))
        log("largest pair-gradient error", f"{worst:.2e}"); tree = grow(p.bins, g, h)
        p.h += apply(tree, p.bins); log("one tree: loss", round(f, 4), "->", round(p.step(False)[0], 4))
    elif cmd == "time":
        form = sys.argv[2]; tr, te, ptr, pte, _ = setup(form, 2022)
        t0 = time.time(); f, g, h, *_ = ptr.step(); t1 = time.time(); tree = grow(ptr.bins, g, h); t2 = time.time()
        log(form, ptr.R, "pairs", ptr.F, "inputs; step", f"{t1 - t0:.1f} s, tree {t2 - t1:.1f} s")
    elif cmd == "inner":
        form = sys.argv[2]; r = boost(form, 2022, ROUNDS, curve=True); c = np.array(r["curve"]); best = int(c.argmin())
        log(form, "2022-23 log loss: start", round(c[0], 5), "best", round(c[best], 5), "at round", best, "of", ROUNDS)
        (OUT / f"inner_{form}.json").write_text(json.dumps(dict(curve=r["curve"], rounds=best, cap=ROUNDS, report=r["report"]), indent=1))
    elif cmd == "choose":
        form = sys.argv[2]; n = json.loads((OUT / f"inner_{form}.json").read_text())["rounds"]; r = boost(form, 2023, n)
        (OUT / f"choose_{form}.pkl").write_bytes(pickle.dumps(r))
    elif cmd == "rule":
        n2 = pickle.loads((IN / "choose_N2.pkl").read_bytes()); n2_gain = against_m0(n2)["minus_M0"]["diff"]; out = {}
        for f in FORMS:
            r = pickle.loads((OUT / f"choose_{f}.pkl").read_bytes()); out[f] = against_m0(r); out[f]["minus_N2"] = against(r, n2); out[f]["report"] = r["report"]
            log("2023-24", f, json.dumps(out[f]))
        t1 = out["T1"]["minus_M0"]; up = t1["interval_90"][1]
        reading = ("the interactions" if up < 0 and t1["diff"] <= n2_gain / 2 else
                   "the network" if up >= 0 or t1["diff"] > n2_gain / 4 else "both")
        send = [f for f in FORMS if out[f]["minus_N2"]["interval_90"][1] < 0]
        out["rule"] = dict(n2_minus_M0=n2_gain, T1_reading=reading, beat_N2=send,
                           confirm=min(send, key=lambda f: out[f]["minus_N2"]["diff"]) if send else None)
        log(json.dumps(out["rule"])); (OUT / "choice.json").write_text(json.dumps(out, indent=1))
    elif cmd == "check2":
        d = pickle.loads((IN / "ops.pkl").read_bytes()); ops = [o for o in d["ops"] if o.season == 2020][:60]
        m0 = pickle.loads((IN / "m0_2022.pkl").read_bytes()); D = NE.Data(ops, m0.opponent_mean); rng = np.random.default_rng(2)
        for name in ("L", "J"):
            sh = NE.shapes({} if name == "L" else NE.FORMS["N2"], D.d, D.k, D.p); th = rng.normal(0, 0.3, sum(int(np.prod(v)) for v in sh.values()))
            zero = [np.zeros((len(g[3]), len(g[0]))) for g in D.groups]; offs = [rng.normal(0, 0.5, z.shape) for z in zero]
            same = abs(objective_off(th, D, sh, 1e-2, zero)[0] - NE.objective(th, D, sh, 1e-2)[0])
            f, g = objective_off(th, D, sh, 1e-2, offs); worst = 0.0
            wc = np.arange(D.d, D.d + D.k)          # weights on the single-precision inputs K: their finite differences are float32 noise (as in neural_energy)
            free = np.setdiff1d(np.arange(len(th)), wc)
            for q in rng.choice(free, min(40, len(free)), replace=False):
                e = np.zeros_like(th); e[q] = 1e-6
                worst = max(worst, abs((objective_off(th + e, D, sh, 1e-2, offs)[0] - objective_off(th - e, D, sh, 1e-2, offs)[0]) / 2e-6 - g[q]) / max(1.0, abs(g[q])))
            gz = objective_off(th, D, sh, 1e-2, zero)[1]; gn = NE.objective(th, D, sh, 1e-2)[1]
            log(name, len(th), "weights; with no trees, against neural_energy.objective: value", f"{same:.1e}", "gradient", f"{abs(gz - gn).max():.1e}",
                "; with trees, largest gradient error off K's weights", f"{worst:.2e}")
    elif cmd == "inner2":
        form = sys.argv[2]; r = combined(form, 2022); cyc = r["report"]["cycles"]; after = [c["next_after_refit"] for c in cyc]
        best = int(np.argmin(after)) + 1; log(form, "2022-23 after each cycle", [round(x, 5) for x in after], "cycles chosen", best)
        (OUT / f"inner2_{form}.json").write_text(json.dumps(dict(rounds=[c["rounds"] for c in cyc][:best], cycles=best, report=r["report"]), indent=1))
    elif cmd == "choose2":
        form = sys.argv[2]; sched = json.loads((OUT / f"inner2_{form}.json").read_text()); r = combined(form, 2023, sched)
        (OUT / f"choose2_{form}.pkl").write_bytes(pickle.dumps(r))
    elif cmd == "rule2":
        n2 = pickle.loads((IN / "choose_N2.pkl").read_bytes()); out = {}
        for f in CHOICES:
            r = pickle.loads((OUT / (f"choose_{f}.pkl" if f == "T2" else f"choose2_{f}.pkl")).read_bytes())
            out[f] = against_m0(r); out[f]["minus_N2"] = against(r, n2); out[f]["report"] = r["report"]; log("2023-24", f, json.dumps(out[f]))
        passing = [f for f in CHOICES if out[f]["minus_N2"]["interval_90"][1] < 0]
        best = min(passing, key=lambda f: out[f]["log_loss"]) if passing else None
        chosen = next(f for f in CHOICES if f in passing and out[f]["log_loss"] <= out[best]["log_loss"] + 0.001) if best else None
        out["rule"] = dict(passing=passing, best=best, chosen=chosen); log(json.dumps(out["rule"])); (OUT / "choice2.json").write_text(json.dumps(out, indent=1))
    elif cmd == "confirm2":
        form = sys.argv[2]; choice = json.loads((OUT / "choice2.json").read_text())["rule"]["chosen"]
        assert form == choice, f"only the form rule2 sends ({choice}) is scored on 2024-25"
        if form == "T2":
            r = boost("T2", 2024, json.loads((OUT / "inner_T2.json").read_text())["rounds"])
        else:
            r = combined(form, 2024, json.loads((OUT / f"inner2_{form}.json").read_text()))
        n2 = pickle.loads((IN / "confirm_N2.pkl").read_bytes()); res = against_m0(r); res["minus_N2"] = against(r, n2)
        res["kept"] = res["minus_N2"]["interval_90"][1] < 0; res["report"] = r["report"]
        log("2024-25", json.dumps(res)); (OUT / "confirm2.json").write_text(json.dumps(res, indent=1)); (OUT / f"confirm2_{form}.pkl").write_bytes(pickle.dumps(r))
    elif cmd == "confirm":
        form = sys.argv[2]; choice = json.loads((OUT / "choice.json").read_text())["rule"]["confirm"]
        assert form == choice, f"only the form the rule sends ({choice}) is scored on 2024-25"
        n = json.loads((OUT / f"inner_{form}.json").read_text())["rounds"]; r = boost(form, 2024, n)
        n2 = pickle.loads((IN / "confirm_N2.pkl").read_bytes()); res = against_m0(r); res["minus_N2"] = against(r, n2)
        res["kept"] = res["minus_N2"]["interval_90"][1] < 0; res["report"] = r["report"]
        log("2024-25", json.dumps(res)); (OUT / "confirm.json").write_text(json.dumps(res, indent=1)); (OUT / f"confirm_{form}.pkl").write_bytes(pickle.dumps(r))


if __name__ == "__main__":
    main()

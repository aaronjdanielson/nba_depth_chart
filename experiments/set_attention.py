"""Idea 11: who else is available, read by attention, before the chart's pair network (N2, pair_net).

For player j of tonight's available set A, a context c_j (8 entries) is made from the other available players' scaled inputs:

    D  pooling    c_j = mean over i in A, i != j, of tanh(V x_i + f)                              (Deep Sets)
    A  attention  c_j = sum over i != j of alpha_ji V x_i,  alpha_j = softmax over i != j of (Q x_j) . (K x_i) / sqrt 8
                                                                                                    (one block, one head)

and the pair network's input [x_i + x_j, x_i * x_j, q_ij] gains [c_i + c_j, c_i * c_j], whose weights (Pc) start at zero, so
each form starts at N2's own fit exactly. N2+ is the control: N2 fitted onward from its own fit, with no context. Penalty 1e-2
on every network weight (N2's), the chart's ridge on the linear ones, L-BFGS-B, at most 3,000 steps. The gradient is PyTorch's,
in double precision; the chart's five inputs stay in single precision, as in idea 7. The rule, written before the fits, is in
docs/literature_ideas.md section 11.

    python experiments/set_attention.py check            # the four checks of the rule
    python experiments/set_attention.py fit D 2023       # D, A or N2+, fitted to <= 2022-23 (cut 2023) or <= 2023-24 (cut 2024)
    python experiments/set_attention.py rule             # D and A on 2023-24 against N2+, then the choice
    python experiments/set_attention.py confirm D        # the chosen form only, with N2+, on 2024-25

Read-only on the hub and the repository; reads DEPTH_CHART_SCRATCH/neural (idea 7) and writes DEPTH_CHART_SCRATCH/attention.
TORCH_THREADS sets PyTorch's threads (default 1)."""
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parent))
import neural_energy as NE  # noqa: E402
from boosted_pairs import against  # noqa: E402
from context import C, SCRATCH, against_m0, log  # noqa: E402

IN, OUT = SCRATCH / "neural", SCRATCH / "attention"
ORDER = ["D", "A"]                          # the simpler first
CONTROL = "N2+"
HC = 8                                      # the context's entries
LAMBDA, MAXITER = 1e-2, 3000
NEW = {"D": ["Pc", "V", "f"], "A": ["Pc", "Qa", "Ka", "V"], CONTROL: []}
torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "1")))
T = torch.float64


def n2(cut):
    """Idea 7's N2, seed 0: fitted to <= 2022-23 (cut 2023) or <= 2023-24 (cut 2024)."""
    r = pickle.loads((IN / {2023: "choose_N2.pkl", 2024: "confirm_N2.pkl"}[cut]).read_bytes())
    assert r["cut"] == cut and r["form"] == "N2" and r["lam"] == LAMBDA
    return r


def start(form, r, seed=0):
    """(shapes, theta): N2's fit, then the form's new weights: Pc and f zero, Q, K and V drawn with ``seed``."""
    sh = dict(r["shapes"]); p = sh["W1"][0]; rng = np.random.default_rng(seed); new = {}
    for name in NEW[form]:
        s = dict(Pc=(2 * HC, sh["Pm"][1]), Qa=(p, HC), Ka=(p, HC), V=(p, HC), f=(HC,))[name]; sh[name] = s
        new[name] = np.zeros(s) if name in ("Pc", "f") else rng.normal(0, 1 / np.sqrt(p), s)
    return sh, np.concatenate([r["theta"], *(new[n].ravel() for n in NEW[form])])


def unpack(theta, sh):
    out, a = {}, 0
    for name, s in sh.items():
        m = int(np.prod(s)); out[name] = theta[a:a + m].reshape(s); a += m
    return out


_INC: dict = {}


def incidence(n):
    if n not in _INC:
        i, j, M = NE.incidence(n); _INC[n] = (torch.from_numpy(i), torch.from_numpy(j), torch.from_numpy(M.astype(np.float64)))
    return _INC[n]


def batches(data):
    """The batches of NE.Data as tensors (sharing the arrays' memory) with the pairs' incidence."""
    out = []
    for Z, X, K, y, Hn, Pr in NE.batches(data):
        out.append((torch.from_numpy(np.ascontiguousarray(Z, dtype=np.float64)), torch.from_numpy(X), torch.from_numpy(K), torch.from_numpy(y).long(),
                    torch.from_numpy(Hn), torch.from_numpy(Pr.astype(np.float64)), *incidence(Z.shape[1])))
    return out


def context(form, t, Hn, mask=None):
    """(b, n, HC) each player's context from the other players of his opening; ``mask`` (b, n): who is available (default all)."""
    n = Hn.shape[1]; other = ~torch.eye(n, dtype=torch.bool)
    if mask is not None:
        other = other & mask[:, None, :]
    if form == "D":
        phi = torch.tanh(Hn @ t["V"] + t["f"]); w = other.to(T)
        return (w @ phi) / w.sum(-1, keepdim=True).clamp(min=1.0)
    q, k, v = Hn @ t["Qa"], Hn @ t["Ka"], Hn @ t["V"]
    logits = (q @ k.transpose(-1, -2) / np.sqrt(HC)).masked_fill(~other, float("-inf"))
    return torch.softmax(logits, -1) @ v


def pair_pre(form, t, Hn, Pr, i, j):
    """(b, pairs, hidden) the pair network's input to its tanh."""
    pre = torch.cat([Hn[:, i] + Hn[:, j], Hn[:, i] * Hn[:, j], Pr], -1) @ t["Pm"] + t["e"]
    if form != CONTROL:
        c = context(form, t, Hn); pre = pre + torch.cat([c[:, i] + c[:, j], c[:, i] * c[:, j]], -1) @ t["Pc"]
    return pre


def energy(form, t, Z, X, K, Hn, Pr, i, j, M):
    """(b, C) the energy of every five."""
    s = X @ t["wl"] + torch.tanh(Hn @ t["W1"] + t["b1"]) @ t["a1"]
    u = s @ Z.T + (K @ t["wc"].to(torch.float32)).to(T)
    return u + (torch.tanh(pair_pre(form, t, Hn, Pr, i, j)) @ t["cp"]) @ M.T


def objective(theta, form, sh, B, n, lam=LAMBDA, ridge=C.RIDGE):
    """The mean log loss with the penalties, and its gradient."""
    tt = torch.tensor(theta, dtype=T, requires_grad=True); tot = 0.0
    for Z, X, K, y, Hn, Pr, i, j, M in B:
        t = unpack(tt, sh); u = energy(form, t, Z, X, K, Hn, Pr, i, j, M)
        loss = (torch.logsumexp(u, 1) - u.gather(1, y[:, None])[:, 0]).sum() / n; loss.backward(); tot += loss.item()
    t = unpack(tt, sh); pen = sum(0.5 * (ridge if k in ("wl", "wc") else lam) * (v ** 2).sum() for k, v in t.items()); pen.backward()
    return tot + pen.item(), tt.grad.numpy().copy()


def losses(theta, form, sh, B):
    """(log loss, whether the most likely five is right) per opening, in NE.order."""
    loss, right = [], []
    with torch.no_grad():
        tt = torch.tensor(theta, dtype=T)
        for Z, X, K, y, Hn, Pr, i, j, M in B:
            u = energy(form, unpack(tt, sh), Z, X, K, Hn, Pr, i, j, M)
            loss.append((torch.logsumexp(u, 1) - u.gather(1, y[:, None])[:, 0]).numpy()); right.append((u.argmax(1) == y).double().numpy())
    return np.concatenate(loss), np.concatenate(right)


def placed(values, te):
    out = np.empty(len(te)); out[NE.order(te)] = values
    return out


def data(cut, r, train=True):
    d = pickle.loads((IN / "ops.pkl").read_bytes()); ops = d["ops"]; m0 = pickle.loads((IN / f"m0_{cut}.pkl").read_bytes())
    tr = [o for o in ops if o.season <= cut]; te = [o for o in ops if o.season == cut + 1]
    return tr, te, NE.Data(tr, m0.opponent_mean, r["mu"], r["sd"]) if train else None, NE.Data(te, m0.opponent_mean, r["mu"], r["sd"])


def fit(form, cut):
    r = n2(cut); tr, te, Dtr, Dte = data(cut, r); Btr, Bte = batches(Dtr), batches(Dte); sh, th = start(form, r)
    l0, _ = losses(th, form, sh, Bte); log(form, cut, "start: next season", round(float(l0.mean()), 4), "N2", round(float(r["loss"].mean()), 4))
    res = minimize(objective, th, args=(form, sh, Btr, Dtr.n), jac=True, method="L-BFGS-B", options=dict(maxiter=MAXITER, ftol=1e-13, gtol=1e-8))
    a, b = losses(res.x, form, sh, Bte)
    report = dict(n_openings=len(tr), mean_loss=float(res.fun), converged=bool(res.success), steps=int(res.nit), message=str(res.message), lam=LAMBDA)
    log(form, cut, report, "; next season", round(float(a.mean()), 4))
    return dict(form=form, cut=cut, keys=[o.key for o in te], loss=placed(a, te), exact=placed(b, te), start_loss=placed(l0, te), report=report,
                weights={}, theta=res.x, shapes=sh)


def check():
    # 1. with the new weights at zero, each form is N2+ exactly, and N2+ is idea 7's N2 (to the single precision of the five's inputs)
    r = n2(2023); _, te, _, Dte = data(2023, r, train=False); B = batches(Dte); sh0, th0 = start(CONTROL, r); base, _ = losses(th0, CONTROL, sh0, B)
    log("1. N2+ at the start against idea 7's N2 on 2023-24: largest difference", f"{np.abs(placed(base, te) - r['loss']).max():.1e}",
        "mean", round(float(base.mean()), 6), round(float(r["loss"].mean()), 6))
    for form in ORDER:
        sh, th = start(form, r); lf, _ = losses(th, form, sh, B); log("1.", form, "at the start against N2+: largest difference", f"{np.abs(lf - base).max():.1e}")
    # 2. the gradient against finite differences (the five's weights wc are left out: single precision)
    d = pickle.loads((IN / "ops.pkl").read_bytes()); ops = [o for o in d["ops"] if o.season == 2020][:60]
    D = NE.Data(ops, np.mean([o.own_build for o in ops], 0)); Bs = batches(D); rng = np.random.default_rng(1)
    for form in [*ORDER, CONTROL]:
        sh, _ = start(form, r); th = rng.normal(0, 0.3, sum(int(np.prod(s)) for s in sh.values())); f, g = objective(th, form, sh, Bs, D.n)
        at = {}; a = 0
        for name, s in sh.items():
            m = int(np.prod(s)); at[name] = np.arange(a, a + m); a += m
        new = np.concatenate([at[n] for n in NEW[form]]) if NEW[form] else np.array([], int)
        old = np.concatenate([at[n] for n in sh if n not in NEW[form] and n != "wc"])
        pick = np.r_[rng.choice(old, 20, replace=False), rng.choice(new, min(20, len(new)), replace=False) if len(new) else []].astype(int); worst = 0.0
        for q in pick:
            e = np.zeros_like(th); e[q] = 1e-6; num = (objective(th + e, form, sh, Bs, D.n)[0] - objective(th - e, form, sh, Bs, D.n)[0]) / 2e-6
            worst = max(worst, abs(num - g[q]) / max(1.0, abs(num)))
        log("2.", form, len(th), "weights;", len(pick), "checked; largest gradient error", f"{worst:.2e}")
    # 3. reordering the players reorders the contexts and leaves every pair's term in place; 4. an unavailable player changes nothing
    Z, X, K, y, Hn, Pr, i, j, M = Bs[0]; n = Hn.shape[1]; P = np.zeros((Hn.shape[0], n, n, Pr.shape[-1]))
    P[:, i.numpy(), j.numpy()] = Pr.numpy(); P[:, j.numpy(), i.numpy()] = Pr.numpy(); perm = rng.permutation(n)
    for form in ORDER:
        sh, _ = start(form, r); t = unpack(torch.tensor(rng.normal(0, 0.5, sum(int(np.prod(s)) for s in sh.values())), dtype=T), sh)
        with torch.no_grad():
            c, cp = context(form, t, Hn), context(form, t, Hn[:, perm])
            full = lambda H, PP: torch.tanh(pair_pre(form, t, H, torch.from_numpy(PP[:, i.numpy(), j.numpy()]), i, j)) @ t["cp"]  # noqa: E731
            v, vp = full(Hn, P).numpy(), full(Hn[:, perm], P[:, perm][:, :, perm]).numpy(); W, Wp = np.zeros((len(v), n, n)), np.zeros((len(v), n, n))
            W[:, i.numpy(), j.numpy()] = v; W = W + W.transpose(0, 2, 1); Wp[:, i.numpy(), j.numpy()] = vp; Wp = Wp + Wp.transpose(0, 2, 1)
            log("3.", form, "context reordered", f"{(cp - c[:, perm]).abs().max().item():.1e}", "pair terms", f"{np.abs(Wp - W[:, perm][:, :, perm]).max():.1e}")
            extra = torch.randn(Hn.shape[0], 4, Hn.shape[2], dtype=T) * 3; mask = torch.cat([torch.ones(Hn.shape[:2], dtype=torch.bool), torch.zeros(Hn.shape[0], 4, dtype=torch.bool)], 1)
            cm = context(form, t, torch.cat([Hn, extra], 1), mask)[:, :n]
            log("4.", form, "with four unavailable players beside them", f"{(cm - c).abs().max().item():.1e}")


def main():
    cmd = sys.argv[1]; OUT.mkdir(parents=True, exist_ok=True)
    if cmd == "check":
        check()
    elif cmd == "fit":
        form, cut = sys.argv[2], int(sys.argv[3]); assert form in [*ORDER, CONTROL] and cut in (2023, 2024)
        (OUT / f"{form}_{cut}.pkl").write_bytes(pickle.dumps(fit(form, cut)))
    elif cmd == "rule":
        res = {f: pickle.loads((OUT / f"{f}_2023.pkl").read_bytes()) for f in [*ORDER, CONTROL]}; ref = n2(2023); out = {}
        for f in [CONTROL, *ORDER]:
            out[f] = against_m0(res[f]); out[f]["minus_N2"] = against(res[f], ref); out[f]["report"] = res[f]["report"]
            if f != CONTROL:
                out[f]["minus_control"] = against(res[f], res[CONTROL])
            log("2023-24", f, json.dumps(out[f]))
        passing = [f for f in ORDER if out[f]["minus_control"]["interval_90"][1] < 0]
        best = min(passing, key=lambda f: out[f]["log_loss"]) if passing else None
        chosen = next(f for f in ORDER if f in passing and out[f]["log_loss"] <= out[best]["log_loss"] + 0.001) if best else None
        out["rule"] = dict(passing=passing, best=best, chosen=chosen); log(json.dumps(out["rule"])); (OUT / "choice.json").write_text(json.dumps(out, indent=1))
    elif cmd == "confirm":
        form = sys.argv[2]; chosen = json.loads((OUT / "choice.json").read_text())["rule"]["chosen"]
        assert form == chosen, f"only the form the rule sends ({chosen}) is scored on 2024-25"
        res, ctl = (pickle.loads((OUT / f"{f}_2024.pkl").read_bytes()) for f in (form, CONTROL)); ref = n2(2024); out = {}
        for f, x in ((CONTROL, ctl), (form, res)):
            out[f] = against_m0(x); out[f]["minus_N2"] = against(x, ref); out[f]["report"] = x["report"]
        out[form]["minus_control"] = against(res, ctl); out["kept"] = out[form]["minus_control"]["interval_90"][1] < 0
        log("2024-25", json.dumps(out)); (OUT / "confirm.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

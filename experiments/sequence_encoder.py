"""Idea 12: a player's recent games, read in order, before the chart's pair network (N2, pair_net).

For player j available in an opening of team T on date d, and each of T's last L = 10 games of the season before d, oldest first:
on the list, counted out, started, minutes over 48, and log(1 + days to d) / log 31 (``ENTRIES``), from the hub's box scores and
inactive lists with the chart's availability rule (games.rosters, dnp_reason_out). A game before the season's tenth is missing.

    W  a window   e_j = tanh(U [s_j1; ...; s_jL] + f), a missing game as zeros with a sixth entry set
    G  in order   e_j = the last state of a GRU (8 hidden units) run over s_j1 .. s_jL, missing games skipped

The pair network's input [x_i + x_j, x_i * x_j, q_ij] gains [e_i + e_j, e_i * e_j], whose weights (Pe) start at zero, so each form
starts at N2's own fit. N2+ is idea 11's control (N2 fitted onward, no new inputs). The penalty on the new weights is chosen from
LAMBDAS on 2022-23; N2's network weights keep 1e-2, the linear ones the chart's ridge. The rule, written before the fits, is in
docs/literature_ideas.md section 12.

    python experiments/sequence_encoder.py seqs            # every opening's sequences (a walk to 1 July 2025 for the players' ids)
    python experiments/sequence_encoder.py check           # the four checks of the rule
    python experiments/sequence_encoder.py inner W 0.1     # fitted to <= 2021-22 from N2's fit to those seasons, scored on 2022-23
    python experiments/sequence_encoder.py pick            # each form's penalty
    python experiments/sequence_encoder.py fit W 2023      # W, G or N2+, fitted to <= 2022-23 (cut 2023) or <= 2023-24 (cut 2024)
    python experiments/sequence_encoder.py rule            # W and G on 2023-24 against N2+, then the choice
    python experiments/sequence_encoder.py confirm W       # the chosen form only, with N2+, on 2024-25

Read-only on the hub and the repository; reads DEPTH_CHART_SCRATCH/neural (idea 7) and boosted/n2_2022.pkl (idea 9), and writes
DEPTH_CHART_SCRATCH/sequence. TORCH_THREADS sets PyTorch's threads (default 1)."""
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parent))
import neural_energy as NE  # noqa: E402
from boosted_pairs import against  # noqa: E402
from context import C, SCRATCH, against_m0, log  # noqa: E402
from nba_depth_chart import hub  # noqa: E402
from nba_depth_chart.build import Inputs, version_dir  # noqa: E402
from nba_depth_chart.games import rosters  # noqa: E402

IN, OUT = SCRATCH / "neural", SCRATCH / "sequence"
ORDER = ["W", "G"]                          # the simpler first
CONTROL = "N2+"
L, HE = 10, 8                               # games read; the encoder's entries
ENTRIES = ["on_list", "out", "started", "minutes_48", "days"]
LAMBDA, LAMBDAS, MAXITER, UNTIL = 1e-2, [1e-2, 1e-1], 3000, "2025-07-01"
NEW = {"W": ["Pe", "U", "f"], "G": ["Pe", "Gx", "Gh", "gb"], CONTROL: []}
torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "1")))
T = torch.float64


def n2(cut):
    """N2 with seed 0, fitted to <= 2021-22 (cut 2022, idea 9's), <= 2022-23 (2023) or <= 2023-24 (2024)."""
    path = {2022: SCRATCH / "boosted" / "n2_2022.pkl", 2023: IN / "choose_N2.pkl", 2024: IN / "confirm_N2.pkl"}[cut]
    r = pickle.loads(path.read_bytes()); assert r["cut"] == cut and r["form"] == "N2" and r["lam"] == LAMBDA
    return r


# The sequences

class Seasons:
    """The team-games of the hub's tables, and who was on each list, for building sequences."""

    def __init__(self, games: pd.DataFrame, box: pd.DataFrame, inactives: pd.DataFrame, dnp_reason_out: bool = True):
        self.date = dict(zip(games.game_id, games.game_date)); self.team_games: dict = {}
        for g in games.itertuples():
            for t in (g.home_team_id, g.away_team_id):
                self.team_games.setdefault((int(t), int(g.season)), []).append((g.game_date, g.game_id))
        for v in self.team_games.values():
            v.sort()
        r = rosters(box, inactives, dnp_reason_out); self.lists: dict = {}
        for g, t, p, a, s, m in zip(r.game_id, r.team_id, r.player_id, r.available, r.starter_box, r.minutes):
            self.lists.setdefault((g, int(t)), {})[int(p)] = (bool(a), bool(s), 0.0 if not a or np.isnan(m) else float(m))

    def sequences(self, team: int, season: int, date, players) -> np.ndarray:
        """(len(players), L, len(ENTRIES) + 1): the team's last L games of the season before ``date``, oldest first, the last entry 1
        for a missing game (whose others are zero)."""
        past = [g for d, g in self.team_games.get((team, season), []) if d < date][-L:]; out = np.zeros((len(players), L, len(ENTRIES) + 1))
        out[:, :L - len(past), -1] = 1.0
        for k, g in enumerate(past, start=L - len(past)):
            lst = self.lists.get((g, team), {}); days = (pd.Timestamp(date) - pd.Timestamp(self.date[g])).days
            for q, p in enumerate(players):
                if p in lst:
                    a, s, m = lst[p]; out[q, k, :4] = (1.0, float(not a), float(s), m / 48.0)
                out[q, k, 4] = np.log1p(days) / np.log(31.0)
        return out


def seqs():
    """Every opening of idea 7's walk, with its players' ids from a walk of today's hub tables (which must give the same openings) and
    their sequences."""
    d = pickle.loads((IN / "ops.pkl").read_bytes()); ops, k = d["ops"], d["constants"]
    assert k == C.Chart.load(version_dir("2026-12-22_last_game") / "chart.json").constants
    inputs = Inputs.read(UNTIL); rows, _ = inputs.walk(True, k); ids = {}
    for r in rows:
        if r.started is not None and int(r.started.sum()) == 5:
            ids[(r.game_id, r.team_id)] = (r.members[r.available], r.feats[r.available])
    bad = [o.key for o in ops if o.key not in ids or not np.array_equal(ids[o.key][1], o.feats)]
    log("openings", len(ops), "matched", len(ops) - len(bad), "differ", len(bad)); assert not bad, bad[:5]
    S = Seasons(inputs.games, inputs.box, inputs.inactives, True)
    out = {o.key: S.sequences(o.key[1], int(o.season), pd.Timestamp(o.date), [int(p) for p in ids[o.key][0]]) for o in ops}
    (OUT / "seqs.pkl").write_bytes(pickle.dumps(dict(seqs=out, ids={o.key: ids[o.key][0] for o in ops})))
    m = np.concatenate([v[:, :, -1].ravel() for v in out.values()]); log("sequences", len(out), "missing games", round(float(m.mean()), 3))


# The fit

def start(form, r, seed=0):
    """(shapes, theta): N2's fit, then the form's new weights: Pe, f and gb zero, U, Gx and Gh drawn with ``seed``."""
    sh = dict(r["shapes"]); rng = np.random.default_rng(seed); new = {}; nin = len(ENTRIES)
    for name in NEW[form]:
        s = dict(Pe=(2 * HE, sh["Pm"][1]), U=(L * (nin + 1), HE), f=(HE,), Gx=(nin, 3 * HE), Gh=(HE, 3 * HE), gb=(3 * HE,))[name]; sh[name] = s
        new[name] = np.zeros(s) if name in ("Pe", "f", "gb") else rng.normal(0, 1 / np.sqrt(s[0]), s)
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


def batches(data, ops, sq):
    """The batches of NE.Data as tensors, each with its openings' sequences (b, n, L, len(ENTRIES) + 1)."""
    by: dict = {}
    for o in ops:
        by.setdefault(len(o.started), []).append(o)
    S = {n: np.stack([sq[o.key] for o in by[n]]) for n in by}; at = {n: 0 for n in by}; out = []
    for Z, X, K, y, Hn, Pr in NE.batches(data):
        n = Z.shape[1]; s = S[n][at[n]:at[n] + len(y)]; at[n] += len(y)
        out.append((torch.from_numpy(np.ascontiguousarray(Z, dtype=np.float64)), torch.from_numpy(X), torch.from_numpy(K), torch.from_numpy(y).long(),
                    torch.from_numpy(Hn), torch.from_numpy(Pr.astype(np.float64)), torch.from_numpy(s), *incidence(n)))
    assert all(at[n] == len(by[n]) for n in by)
    return out


def encode(form, t, s):
    """(b, n, HE) each player's summary of his sequence s (b, n, L, len(ENTRIES) + 1)."""
    if form == "W":
        return torch.tanh(s.reshape(*s.shape[:2], -1) @ t["U"] + t["f"])
    x, keep = s[..., :len(ENTRIES)], 1.0 - s[..., -1:]; h = torch.zeros(*s.shape[:2], HE, dtype=T)
    for k in range(L):
        gx, gh = x[:, :, k] @ t["Gx"] + t["gb"], h @ t["Gh"][:, :2 * HE]              # Cho et al. 2014: the reset gate before the weights
        z = torch.sigmoid(gx[..., :HE] + gh[..., :HE]); r = torch.sigmoid(gx[..., HE:2 * HE] + gh[..., HE:])
        cand = torch.tanh(gx[..., 2 * HE:] + (r * h) @ t["Gh"][:, 2 * HE:])
        new = (1 - z) * cand + z * h; h = keep[:, :, k] * new + (1 - keep[:, :, k]) * h
    return h


def energy(form, t, Z, X, K, Hn, Pr, S, i, j, M):
    """(b, C) the energy of every five."""
    s = X @ t["wl"] + torch.tanh(Hn @ t["W1"] + t["b1"]) @ t["a1"]
    u = s @ Z.T + (K @ t["wc"].to(torch.float32)).to(T)
    pre = torch.cat([Hn[:, i] + Hn[:, j], Hn[:, i] * Hn[:, j], Pr], -1) @ t["Pm"] + t["e"]
    if form != CONTROL:
        e = encode(form, t, S); pre = pre + torch.cat([e[:, i] + e[:, j], e[:, i] * e[:, j]], -1) @ t["Pe"]
    return u + (torch.tanh(pre) @ t["cp"]) @ M.T


def objective(theta, form, sh, B, n, lam_e, lam=LAMBDA, ridge=C.RIDGE):
    tt = torch.tensor(theta, dtype=T, requires_grad=True); tot = 0.0
    for Z, X, K, y, Hn, Pr, S, i, j, M in B:
        t = unpack(tt, sh); u = energy(form, t, Z, X, K, Hn, Pr, S, i, j, M)
        loss = (torch.logsumexp(u, 1) - u.gather(1, y[:, None])[:, 0]).sum() / n; loss.backward(); tot += loss.item()
    t = unpack(tt, sh)
    pen = sum(0.5 * (ridge if k in ("wl", "wc") else lam_e if k in NEW[form] else lam) * (v ** 2).sum() for k, v in t.items()); pen.backward()
    return tot + pen.item(), tt.grad.numpy().copy()


def losses(theta, form, sh, B):
    loss, right = [], []
    with torch.no_grad():
        tt = torch.tensor(theta, dtype=T)
        for Z, X, K, y, Hn, Pr, S, i, j, M in B:
            u = energy(form, unpack(tt, sh), Z, X, K, Hn, Pr, S, i, j, M)
            loss.append((torch.logsumexp(u, 1) - u.gather(1, y[:, None])[:, 0]).numpy()); right.append((u.argmax(1) == y).double().numpy())
    return np.concatenate(loss), np.concatenate(right)


def placed(values, te):
    out = np.empty(len(te)); out[NE.order(te)] = values
    return out


def data(cut, r, train=True):
    d = pickle.loads((IN / "ops.pkl").read_bytes()); ops = d["ops"]; m0 = pickle.loads((IN / f"m0_{cut}.pkl").read_bytes())
    sq = pickle.loads((OUT / "seqs.pkl").read_bytes())["seqs"]
    tr = [o for o in ops if o.season <= cut]; te = [o for o in ops if o.season == cut + 1]
    Btr = batches(NE.Data(tr, m0.opponent_mean, r["mu"], r["sd"]), tr, sq) if train else None
    return tr, te, Btr, batches(NE.Data(te, m0.opponent_mean, r["mu"], r["sd"]), te, sq)


def fit(form, cut, lam_e):
    r = n2(cut); tr, te, Btr, Bte = data(cut, r); sh, th = start(form, r)
    l0, _ = losses(th, form, sh, Bte); log(form, cut, lam_e, "start: next season", round(float(l0.mean()), 4), "N2", round(float(r["loss"].mean()), 4))
    res = minimize(objective, th, args=(form, sh, Btr, len(tr), lam_e), jac=True, method="L-BFGS-B", options=dict(maxiter=MAXITER, ftol=1e-13, gtol=1e-8))
    a, b = losses(res.x, form, sh, Bte)
    report = dict(n_openings=len(tr), mean_loss=float(res.fun), converged=bool(res.success), steps=int(res.nit), message=str(res.message), lam=LAMBDA, lam_e=lam_e)
    log(form, cut, report, "; next season", round(float(a.mean()), 4))
    return dict(form=form, cut=cut, keys=[o.key for o in te], loss=placed(a, te), exact=placed(b, te), start_loss=placed(l0, te), report=report,
                weights={"lam_e": lam_e}, theta=res.x, shapes=sh)


def check():
    # 1. with Pe at zero each form is N2+ exactly
    r = n2(2023); _, te, _, B = data(2023, r, train=False); sh0, th0 = start(CONTROL, r); base, _ = losses(th0, CONTROL, sh0, B)
    log("1. N2+ at the start against idea 7's N2 on 2023-24: largest difference", f"{np.abs(placed(base, te) - r['loss']).max():.1e}")
    for form in ORDER:
        sh, th = start(form, r); lf, _ = losses(th, form, sh, B); log("1.", form, "at the start against N2+: largest difference", f"{np.abs(lf - base).max():.1e}")
    # 2. the gradient against finite differences (the five's weights wc left out: single precision)
    d = pickle.loads((IN / "ops.pkl").read_bytes()); sq = pickle.loads((OUT / "seqs.pkl").read_bytes()); ops = [o for o in d["ops"] if o.season == 2020][600:660]       # mid-season
    D = NE.Data(ops, np.mean([o.own_build for o in ops], 0)); Bs = batches(D, ops, sq["seqs"]); rng = np.random.default_rng(1)
    for form in [*ORDER, CONTROL]:
        sh, _ = start(form, r); th = rng.normal(0, 0.3, sum(int(np.prod(s)) for s in sh.values())); f, g = objective(th, form, sh, Bs, len(ops), 0.1)
        at, a = {}, 0
        for name, s in sh.items():
            m = int(np.prod(s)); at[name] = np.arange(a, a + m); a += m
        new = np.concatenate([at[n] for n in NEW[form]]) if NEW[form] else np.array([], int)
        old = np.concatenate([at[n] for n in sh if n not in NEW[form] and n != "wc"])
        pick = np.r_[rng.choice(old, 20, replace=False), rng.choice(new, min(20, len(new)), replace=False) if len(new) else []].astype(int); worst = 0.0
        for q in pick:
            e = np.zeros_like(th); e[q] = 1e-6; num = (objective(th + e, form, sh, Bs, len(ops), 0.1)[0] - objective(th - e, form, sh, Bs, len(ops), 0.1)[0]) / 2e-6
            worst = max(worst, abs(num - g[q]) / max(1.0, abs(num)))
        log("2.", form, len(th), "weights;", len(pick), "checked; largest gradient error", f"{worst:.2e}")
    # 3. no game on or after the opening's date enters: sequences rebuilt from the tables cut before each date are the same
    inputs = Inputs.read(UNTIL); allops = d["ops"]; sample = [allops[q] for q in rng.choice(len(allops), 40, replace=False)]; worst = 0.0
    for o in sample:
        before = inputs.games[inputs.games.game_date < pd.Timestamp(o.date)]; keep = set(before.game_id)
        S = Seasons(before, inputs.box[inputs.box.GAME_ID.isin(keep)], inputs.inactives[inputs.inactives.GAME_ID.isin(keep)], True)
        got = S.sequences(o.key[1], int(o.season), pd.Timestamp(o.date), [int(p) for p in sq["ids"][o.key]]); worst = max(worst, np.abs(got - sq["seqs"][o.key]).max())
    log("3. 40 openings, sequences from the tables cut before the date: largest difference", worst)
    # 4. missing games carry nothing in G; in W they are zeros with the sixth entry set
    s = np.stack([sq["seqs"][o.key] for o in ops if len(o.started) == len(ops[0].started)]); miss = s[..., -1] == 1
    log("4. W: missing games' entries", float(np.abs(s[..., :-1][miss]).max()) if miss.any() else "none here", "share missing", round(float(miss.mean()), 3))
    sh, _ = start("G", r); t = unpack(torch.tensor(rng.normal(0, 0.5, sum(int(np.prod(v)) for v in sh.values())), dtype=T), sh)
    x = torch.from_numpy(s.copy()); x[..., -1] = 0.0; x[:, :, :4, -1] = 1.0; y = x.clone(); y[:, :, :4, :-1] = torch.randn(*y[:, :, :4, :-1].shape, dtype=T) * 5
    with torch.no_grad():
        log("4. G: the first four games marked missing, their entries changed: largest change of e", f"{(encode('G', t, x) - encode('G', t, y)).abs().max().item():.1e}")


def main():
    cmd = sys.argv[1]; OUT.mkdir(parents=True, exist_ok=True)
    if cmd == "seqs":
        seqs()
    elif cmd == "check":
        check()
    elif cmd == "inner":
        form, lam_e = sys.argv[2], float(sys.argv[3]); assert form in ORDER and lam_e in LAMBDAS; r = fit(form, 2022, lam_e)
        (OUT / f"inner_{form}_{lam_e:g}.json").write_text(json.dumps(dict(loss=float(r["loss"].mean()), report=r["report"]), indent=1))
    elif cmd == "pick":
        out = {f: {f"{x:g}": json.loads((OUT / f"inner_{f}_{x:g}.json").read_text()) for x in LAMBDAS} for f in ORDER}
        pick = {f: float(min(out[f], key=lambda x: out[f][x]["loss"])) for f in ORDER}; log("inner", json.dumps(out), "chosen", pick)
        (OUT / "inner.json").write_text(json.dumps(dict(by_lambda=out, lam_e=pick), indent=1))
    elif cmd == "fit":
        form, cut = sys.argv[2], int(sys.argv[3]); assert form in [*ORDER, CONTROL] and cut in (2023, 2024)
        lam_e = LAMBDA if form == CONTROL else json.loads((OUT / "inner.json").read_text())["lam_e"][form]
        (OUT / f"{form}_{cut}.pkl").write_bytes(pickle.dumps(fit(form, cut, lam_e)))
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

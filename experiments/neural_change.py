"""A neural every-change law, its encoder shared with the chart's (docs/literature_ideas.md, idea 8).

The law in service (``change.py``, 2026-12-26_starter_copy) scores a bench player j at a change as s_j = x_j . (w + sum_r w_r +
started_j u), linear in his 28 inputs x_j, and a set I that comes in as sum_{j in I} s_j plus the pair terms of those who come in
together. The forms here add to s_j (everything else as in service):

    S    the chart's pair encoder, frozen: for each leaver i, the 8 hidden units of the chart's pair network
         h_ij = tanh(W2 [r_i + r_j, r_i * r_j, c^H_ij] + b2)  (net.py, the chart's own weights and scaling),
         s_j += sum_{i in Out} h_ij . (g + sum_r g_r)             40 linear weights, no network fitted
    C1   a player network on the law's own inputs:      s_j += a . tanh(W [x~_j, rho] + b)                        16 hidden
    C2   C1 with the chart's 42 player inputs:         s_j += a . tanh(W [x~_j, rho, r~_j] + b)                  16 hidden
    C2S  C2 and S
    C3   C2 and a network between j and each leaver:   s_j += sum_{i in Out} c . tanh(P [r~_i + r~_j, r~_i * r~_j, c^H_ij, rho] + e)   8 hidden

x~_j is x_j standardized on the fit's bench players; rho the change's four regimes (0/1); r_j the chart's player inputs (priority,
vacancy, roles: ``chart.net_inputs``), r~_j standardized on the fit's bench players; c^H_ij the chart's pair history
(``replacement.pair_inputs``). Exact penalised likelihood over every set that could have come in, L-BFGS-B (as change.fit) with
the gradient from PyTorch (float64, CPU), from the linear law fitted to the same seasons (C0), the networks' output weights at zero
and their other weights drawn with seed 0 (normal, sd 1 / sqrt(fan-in)); the linear weights keep change.RIDGE, the networks' weights
carry 0.5 lambda |theta|^2. The rule, written before any score, is in docs/literature_ideas.md.

    python experiments/neural_change.py prep             # the walk to 1 July 2025: every change of 2018-19 .. 2024-25, with the chart's inputs
    python experiments/neural_change.py parity           # the torch law with the stored weights against change.score, 2024-25
    python experiments/neural_change.py linear 2023      # C0 fitted to seasons <= 2022-23 (also 2022, 2024), scored on the next
    python experiments/neural_change.py fit C2 2022 1e-3 # a form fitted to <= 2021-22 with lambda 1e-3, scored on 2022-23 (inner)
    python experiments/neural_change.py fit C2 2023      # with the lambda its inner fits picked, scored on 2023-24 (choose)
    python experiments/neural_change.py rule             # the rule on 2023-24, against C0
    python experiments/neural_change.py fit C2 2024      # the chosen form only, scored on 2024-25 (confirm)

Seasons are named by the year they end (2023 is 2022-23). Read-only on the hub and the repository; writes to
DEPTH_CHART_SCRATCH/neural_change."""
import json
import os
import pickle
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nba_depth_chart import change as K, entry as E, hub  # noqa: E402
from nba_depth_chart.build import Inputs, change_in_service, in_service, version_dir  # noqa: E402
from nba_depth_chart.chart import priority_inputs  # noqa: E402
from nba_depth_chart.games import Listings, rosters  # noqa: E402
from nba_depth_chart.history import History, load_games, walk  # noqa: E402
from nba_depth_chart.replacement import pair_inputs, vacancy_inputs  # noqa: E402

OUT = Path(os.environ.get("DEPTH_CHART_SCRATCH", tempfile.gettempdir())) / "neural_change"
LAST = 2025                                     # 2024-25: nothing later is read
CHOICE_CHART = Path(os.environ.get("DEPTH_CHART_SCRATCH", tempfile.gettempdir())) / "neural" / "choose_N2.pkl"   # idea 7's N2, fitted to <= 2022-23
FORMS = {"S": dict(shared=True), "C1": dict(player="own"), "C2": dict(player="chart"), "C2S": dict(player="chart", shared=True),
         "C3": dict(player="chart", leave=8)}
ORDER = ["S", "C1", "C2", "C2S", "C3"]
LAMBDAS = [1e-2, 1e-3, 1e-4]
INNER = {"C1": "C2", "C2": "C2", "C2S": "C2", "C3": "C2"}   # whose inner fits give a form its lambda: C2's, for all (the rule)
PLAYER_HIDDEN, STEPS, CHUNK = 16, 1500, 4000
NR = len(K.REGIMES); NB = len(K.BASE); NT = len(K.TOGETHER)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ---------------------------------------------------------------------------------------------------------------- the walk

def kind(sl, si, k):
    return ("bench for bench" if sl == 0 and si == 0 else "starter for starter" if sl == k and si == k else
            "bench in for starter" if sl == k and si == 0 else "starter in for bench" if sl == 0 and si == k else "mixed")


def prep() -> None:
    """Every change of 2018-19 .. 2024-25 as change.game_events makes it, with where its bench and leavers sit among the team-game's
    players, and per team-game the chart's player inputs r (raw), its pair history c^H and the law's together inputs."""
    t0 = time.time(); name, chart = in_service(); const = chart.constants; law_name, law = change_in_service()
    inp = Inputs.read("2025-07-01"); fouls, ejected, scores = {}, {}, {}
    for s in sorted(inp.games.season.unique().tolist()):
        if s <= LAST:
            f, e = K.fouls(hub.actions(int(s))); fouls.update(f); ejected.update(e); scores.update(K.margins(hub.scores(int(s))))
    log(f"actions read {time.time() - t0:.0f}s")
    h = History(Listings(inp.seasons, inp.directory), const); tgs, evs, last, left_out = [], [], [], Counter()
    for r, g in walk(load_games(inp.games, rosters(inp.box, inp.inactives, chart.dnp_reason_out), hub.stints), h, with_games=True):
        if r.season > LAST:
            break
        es = K.game_events(r, g, const, fouls, ejected, scores, left_out)
        if not es:
            continue
        assert [int(p) for p in g.members] == [int(p) for p in r.members]
        c = E.counted(r.feats, r.roles, r.pairs, const); v = vacancy_inputs(r.feats, r.roles, r.pairs, r.available, r.members, r.past, const)
        tg = len(tgs); tgs.append(dict(game=r.game_id, team=r.team_id, season=r.season, r=np.concatenate([priority_inputs(r.feats), v, r.roles], 1),
                                       qh=pair_inputs(r.feats, r.roles, r.pairs, const).astype(np.float32), stay=c.stay.astype(np.float32)))
        X = g.matrix(); at = {int(p): q for q, p in enumerate(g.members)}
        for e in es:
            b = np.array([at[int(p)] for p in e.bench]); o = np.flatnonzero(X[e.t - 1] & ~X[e.t])
            P = tgs[tg]["stay"][np.ix_(b, b)].copy(); P[np.arange(len(b)), np.arange(len(b))] = 0.0
            assert len(o) == e.k and np.array_equal(P, e.pairs)
            evs.append(dict(tg=tg, b=b, o=o, base=e.base, came_in=e.came_in, regimes=e.regimes, k=e.k, t=e.t, season=e.season, game=e.game_id,
                            margin=e.margin, who_left=e.who_left, kind=kind(e.starters_left, e.starters_in, e.k)))
            if e.season == LAST:
                last.append(e)
    sc = K.score(law, last); stored = dict(law=law_name, loss=sc["loss"], right=sc["right"])
    log(f"the law in service on 2024-25: {sc['loss'].mean():.4f} over {len(last):,} changes")
    (OUT / "events.pkl").write_bytes(pickle.dumps(dict(events=evs, teamgames=tgs, left_out=dict(left_out), chart=name, stored=stored), protocol=5))
    n = Counter(e["season"] for e in evs)
    log(f"prep {time.time() - t0:.0f}s: {len(evs):,} changes {dict(sorted(n.items()))}; left out {dict(left_out)}")


def load():
    return pickle.loads((OUT / "events.pkl").read_bytes())


# ---------------------------------------------------------------------------------------------------------------- the data

def chart_encoder(cut: int):
    """The chart whose frozen pair encoder S uses: idea 7's N2 fitted to <= 2022-23 for the inner and choice fits, the chart in
    service (fitted to <= 2023-24) for the confirmation. (mean, scale, W2 (88 + 4, 8), b2 (8,))."""
    if cut <= 2023:
        d = pickle.loads(CHOICE_CHART.read_bytes()); assert d["cut"] == 2023 and d["form"] == "N2"
        sh, a, t = d["shapes"], 0, {}
        for n, s in sh.items():
            m = int(np.prod(s)); t[n] = d["theta"][a:a + m].reshape(s); a += m
        return d["mu"], d["sd"], t["Pm"], t["e"]
    _, ch = in_service(); assert ch.net is not None
    return ch.net.mean, ch.net.scale, ch.net.P, ch.net.e


class Data:
    """The changes of some seasons, grouped by bench length n and number in k, as torch tensors (float64)."""

    def __init__(self, d, seasons, form, cut, scale=None):
        import torch
        evs = [e for e in d["events"] if e["season"] in seasons]; tgs = d["teamgames"]; f = FORMS.get(form, {})
        self.n = len(evs); self.meta = evs
        if scale is None:
            X = np.concatenate([e["base"] for e in evs]); R = np.concatenate([tgs[e["tg"]]["r"][e["b"]] for e in evs])
            scale = dict(mx=X.mean(0), sx=np.maximum(X.std(0), 1e-6), mr=R.mean(0), sr=np.maximum(R.std(0), 1e-6))
        self.scale = scale
        enc = chart_encoder(cut) if f.get("shared") else None
        by = {}
        for q, e in enumerate(evs):
            by.setdefault((len(e["came_in"]), int(e["came_in"].sum())), []).append(q)
        T = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float64)          # noqa: E731
        self.groups = []
        for (n, k), qs in sorted(by.items()):
            Z = E.subsets(n, k); at = {tuple(np.flatnonzero(z).tolist()): i for i, z in enumerate(Z)}
            for a in range(0, len(qs), CHUNK):
                es = [evs[q] for q in qs[a:a + CHUNK]]; g = dict(Z=T(Z), places=np.array(qs[a:a + CHUNK]))
                g["X"] = T(np.stack([e["base"] for e in es])); g["R"] = T(np.stack([np.r_[1.0, e["regimes"].astype(float)] for e in es]))
                g["y"] = torch.as_tensor([at[tuple(np.flatnonzero(e["came_in"]).tolist())] for e in es])
                if k > 1:
                    P = np.stack([_stay(tgs[e["tg"]], e) for e in es])
                    g["Q"] = T(K.together(Z, P))
                if f.get("player") == "chart" or f.get("leave") or f.get("shared"):
                    r = np.stack([tgs[e["tg"]]["r"][e["b"]] for e in es]); ro = np.stack([tgs[e["tg"]]["r"][e["o"]] for e in es])
                    qh = np.stack([tgs[e["tg"]]["qh"][np.ix_(e["b"], e["o"])] for e in es])
                    if f.get("player") == "chart" or f.get("leave"):
                        g["r"] = T((r - scale["mr"]) / scale["sr"]); g["ro"] = T((ro - scale["mr"]) / scale["sr"]); g["qh"] = T(qh)
                    if enc is not None:
                        mu, sd, W2, b2 = enc; rj = (r - mu) / sd; ri = (ro - mu) / sd; p = len(mu)
                        pre = (np.einsum("enf,fh->enh", rj, W2[:p])[:, :, None] + np.einsum("ekf,fh->ekh", ri, W2[:p])[:, None]
                               + np.einsum("enf,ekf,fh->enkh", rj, ri, W2[p:2 * p], optimize=True) + qh @ W2[2 * p:] + b2)
                        g["S"] = T(np.tanh(pre).sum(2))                       # (E, n, 8): summed over the leavers
                self.groups.append(g)
        log(f"data {form} seasons {min(seasons)}..{max(seasons)}: {self.n:,} changes, {len(self.groups)} batches")


def _stay(tg, e):
    """The law's together inputs among the event's bench (change.Event.pairs): the walk's stay inputs, zero on the diagonal."""
    P = tg["stay"][np.ix_(e["b"], e["b"])].copy(); P[np.arange(len(e["b"])), np.arange(len(e["b"]))] = 0.0
    return P


# ---------------------------------------------------------------------------------------------------------------- the model

def shapes(form: str) -> dict:
    f = FORMS.get(form, {}); sh = dict(w=(1 + NR, NB), v=(1 + NR, NT), u=(NB,))
    if f.get("shared"):
        sh["g"] = (1 + NR, 8)
    if f.get("player"):
        p = NB + NR + (42 if f["player"] == "chart" else 0); sh.update(W=(p, PLAYER_HIDDEN), b=(PLAYER_HIDDEN,), a=(PLAYER_HIDDEN,))
    if f.get("leave"):
        h = f["leave"]; sh.update(P=(2 * 42 + 4 + NR, h), e=(h,), c=(h,))
    return sh


LINEAR = ("w", "v", "u", "g")


def ridge_of(name):
    """The linear weights' ridge, as change.ridge_vector: RIDGE[0] on the shared row, RIDGE[1] on the regimes' copies and the starters'."""
    import torch
    if name == "u":
        return K.RIDGE[1]
    r = torch.full((1 + NR, 1), K.RIDGE[1], dtype=torch.float64); r[0] = K.RIDGE[0]
    return r


def utilities(t: dict, g: dict, scale: dict, form: str):
    """(E, sets) the utility of every set of a batch."""
    import torch
    X, R = g["X"], g["R"]; f = FORMS.get(form, {})
    s = (X * (R @ t["w"])[:, None, :]).sum(-1) + X[:, :, K._ST] * (X @ t["u"])
    if "g" in t:
        s = s + (g["S"] * (R @ t["g"])[:, None, :]).sum(-1)
    if "W" in t:
        mx, sx = scale["tx"]; rho = R[:, None, 1:].expand(-1, X.shape[1], -1); parts = [(X - mx) / sx, rho]
        if f["player"] == "chart":
            parts.append(g["r"])
        s = s + torch.tanh(torch.cat(parts, -1) @ t["W"] + t["b"]) @ t["a"]
    if "P" in t:
        p = 42; P = t["P"]; rj, ri = g["r"], g["ro"]
        pre = ((rj @ P[:p])[:, :, None] + (ri @ P[:p])[:, None] + (rj[:, :, None] * ri[:, None]) @ P[p:2 * p] + g["qh"] @ P[2 * p:2 * p + 4]
               + (R[:, 1:] @ P[2 * p + 4:])[:, None, None] + t["e"])
        s = s + (torch.tanh(pre) @ t["c"]).sum(2)
    u = s @ g["Z"].T
    if "Q" in g:
        u = u + torch.einsum("ecf,ef->ec", g["Q"], R @ t["v"])
    return u


def unpack(theta, sh):
    out, a = {}, 0
    for n, s in sh.items():
        m = int(np.prod(s)); out[n] = theta[a:a + m].reshape(s); a += m
    return out


def objective_fn(data: Data, form: str, lam: float):
    """theta (numpy) -> (the mean log loss plus the penalties, its gradient)."""
    import torch
    sh = shapes(form); scale = dict(data.scale, tx=(torch.as_tensor(data.scale["mx"]), torch.as_tensor(data.scale["sx"])))
    ridge = {n: ridge_of(n) for n in ("w", "v", "g")}; ridge["u"] = K.RIDGE[1]

    def f(theta):
        th = torch.tensor(theta, dtype=torch.float64, requires_grad=True); t = unpack(th, sh); total = 0.0
        for g in data.groups:
            u = utilities(t, g, scale, form); loss = (torch.logsumexp(u, 1) - u.gather(1, g["y"][:, None])[:, 0]).sum() / data.n
            loss.backward(); total += float(loss.detach())
        th2 = torch.tensor(theta, dtype=torch.float64, requires_grad=True); t2 = unpack(th2, sh); pen = 0.0
        for n, x in t2.items():
            w = ridge[n] if n in LINEAR else lam; pen = pen + 0.5 * (w * x * x).sum()
        pen.backward()
        return total + float(pen.detach()), (th.grad + th2.grad).numpy().astype(np.float64)
    return f


def score(data: Data, form: str, theta) -> dict:
    import torch
    sh = shapes(form); scale = dict(data.scale, tx=(torch.as_tensor(data.scale["mx"]), torch.as_tensor(data.scale["sx"])))
    t = unpack(torch.as_tensor(theta, dtype=torch.float64), sh); loss, right = np.zeros(data.n), np.zeros(data.n, bool)
    with torch.no_grad():
        for g in data.groups:
            u = utilities(t, g, scale, form); lz = torch.logsumexp(u, 1); y = g["y"]
            loss[g["places"]] = (lz - u.gather(1, y[:, None])[:, 0]).numpy(); right[g["places"]] = (u.argmax(1) == y).numpy()
    m = data.meta
    return dict(loss=loss, right=right, who_left=np.array([e["who_left"] for e in m]), kind=np.array([e["kind"] for e in m]),
                k=np.array([e["k"] for e in m]), game=np.array([e["game"] for e in m]), t=np.array([e["t"] for e in m]),
                margin=np.array([e["margin"] for e in m]))


def law_theta(law: K.Change) -> np.ndarray:
    """A stored law's weights in this file's order (w, v, u)."""
    return np.concatenate([law.weights[:K._NP], law.weights[K._NP:K._NQ], law.weights[K._NQ:]])


def start(form: str, linear: np.ndarray, seed: int = 0) -> np.ndarray:
    sh = shapes(form); rng = np.random.default_rng(seed); parts = [linear]
    for n, s in list(sh.items())[3:]:
        if n in ("a", "c", "g", "b", "e"):
            parts.append(np.zeros(s).ravel())
        else:
            parts.append(rng.normal(0.0, 1.0 / np.sqrt(s[0]), s).ravel())
    return np.concatenate(parts)


def minimize(data, form, lam, theta0, steps):
    from scipy.optimize import minimize as mz
    f = objective_fn(data, form, lam); t0 = time.time(); calls = [0]

    def fg(th):
        calls[0] += 1; v, g = f(th)
        if calls[0] % 25 == 0:
            log(f"  {form} call {calls[0]} f {v:.6f} |g| {np.abs(g).max():.2e} ({time.time() - t0:.0f}s)")
        return v, g
    res = mz(fg, theta0, jac=True, method=E.SOLVER, options=dict(maxiter=steps))
    return res, dict(mean_loss=float(res.fun), converged=bool(res.success), steps=int(res.nit), calls=calls[0], message=str(res.message),
                     seconds=round(time.time() - t0))


# ---------------------------------------------------------------------------------------------------------------- the commands

def seasons_to(cut):
    return set(range(2019, cut + 1))


def parity() -> None:
    """The torch law with the stored weights of the law in service reproduces change.score's loss on every change of 2024-25."""
    d = load(); law_name, law = change_in_service(); assert law_name == d["stored"]["law"]
    data = Data(d, {LAST}, "C0", LAST); sc = score(data, "C0", law_theta(law)); diff = np.abs(sc["loss"] - d["stored"]["loss"])
    log(f"parity on {data.n:,} changes of 2024-25: torch {sc['loss'].mean():.6f}, change.score {d['stored']['loss'].mean():.6f}, "
        f"largest difference {diff.max():.2e}")
    assert diff.max() < 1e-9 and np.array_equal(sc["right"], d["stored"]["right"])
    th = law_theta(law); f = objective_fn(data, "C0", 0.0); v, g = f(th); rng = np.random.default_rng(0); i = rng.integers(0, len(th), 5)
    for j in i:                                                     # the gradient against central differences
        e = np.zeros_like(th); e[j] = 1e-6; fd = (f(th + e)[0] - f(th - e)[0]) / 2e-6; log(f"  gradient {j}: {g[j]:.8f} against {fd:.8f}")


def linear(cut: int) -> None:
    d = load(); tr = Data(d, seasons_to(cut), "C0", cut); res, rep = minimize(tr, "C0", 0.0, np.zeros(sum(int(np.prod(s)) for s in shapes("C0").values())), K.SOLVER_OPTIONS["maxiter"])
    te = Data(d, {cut + 1}, "C0", cut, tr.scale); sc = score(te, "C0", res.x)
    np.savez(OUT / f"C0_{cut}.npz", theta=res.x, **sc); (OUT / f"C0_{cut}.json").write_text(json.dumps(dict(report=rep, n=tr.n, next_loss=float(sc["loss"].mean())), indent=1))
    log(f"C0 fitted to <= {cut}: {rep}; {cut + 1} log loss {sc['loss'].mean():.4f} over {te.n:,} changes")


def picked(form: str) -> float:
    """The lambda whose inner fit (<= 2021-22) gave the lower 2022-23 log loss."""
    src = INNER[form]; got = {lam: json.loads((OUT / f"{src}_2022_{lam:g}.json").read_text())["next_loss"] for lam in LAMBDAS}
    return min(got, key=got.get)


def fit(form: str, cut: int, lam: float | None = None) -> None:
    d = load(); lam = picked(form) if lam is None else lam; linear0 = np.load(OUT / f"C0_{cut}.npz")["theta"]
    tr = Data(d, seasons_to(cut), form, cut); f0, _ = objective_fn(tr, "C0", 0.0)(linear0)
    res, rep = minimize(tr, form, lam, start(form, linear0), STEPS)
    te = Data(d, {cut + 1}, form, cut, tr.scale); sc = score(te, form, res.x); tag = f"{form}_{cut}" + (f"_{lam:g}" if cut == 2022 else "")
    np.savez(OUT / f"{tag}.npz", theta=res.x, **sc)
    (OUT / f"{tag}.json").write_text(json.dumps(dict(form=form, cut=cut, lam=lam, report=rep, start_objective=f0, n=tr.n, next_loss=float(sc["loss"].mean()),
                                                     scale={k: v.tolist() for k, v in tr.scale.items()}), indent=1))
    log(f"{tag} (lambda {lam:g}): {rep}; {cut + 1} log loss {sc['loss'].mean():.4f}, set right {sc['right'].mean():.4f}")


def interval(d, games, n=2000, seed=0):
    at = {g: q for q, g in enumerate(dict.fromkeys(games))}; g = np.array([at[x] for x in games]); S, N = np.bincount(g, d), np.bincount(g)
    rng = np.random.default_rng(seed); ms = [S[i].sum() / N[i].sum() for i in (rng.integers(0, len(S), len(S)) for _ in range(n))]
    return [round(float(np.quantile(ms, 0.05)), 4), round(float(np.quantile(ms, 0.95)), 4)]


def against(r, b):
    d = r["loss"] - b["loss"]; game = list(b["game"])

    def sub(m):
        return dict(n=int(m.sum()), diff=round(float(d[m].mean()), 4), interval_90=interval(d[m], [x for x, y in zip(game, m) if y]))
    per = np.minimum(b["t"] // 720, 3) + 1
    return dict(log_loss=round(float(r["loss"].mean()), 4), set_right=round(float(r["right"].mean()), 4), minus_reference=sub(np.ones(len(d), bool)),
                by_number_in={"1": sub(b["k"] == 1), "2": sub(b["k"] == 2), "3 or more": sub(b["k"] >= 3)},
                by_who_left={k: sub(b["who_left"] == k) for k in sorted(set(b["who_left"]))},
                by_who_came_in={k: sub(b["kind"] == k) for k in sorted(set(b["kind"]))}, by_period={int(p): sub(per == p) for p in (1, 2, 3, 4)})


def rule() -> None:
    b = np.load(OUT / "C0_2023.npz"); out = dict(C0=dict(log_loss=round(float(b["loss"].mean()), 4), set_right=round(float(b["right"].mean()), 4)))
    for f in ORDER:
        if (OUT / f"{f}_2023.npz").exists():
            out[f] = against(np.load(OUT / f"{f}_2023.npz"), b); out[f]["lambda"] = json.loads((OUT / f"{f}_2023.json").read_text())["lam"]
    passing = [f for f in ORDER if f in out and out[f]["minus_reference"]["interval_90"][1] < 0]
    best = min(passing, key=lambda f: out[f]["log_loss"]) if passing else None
    chosen = next((f for f in ORDER if f in passing and out[f]["log_loss"] <= out[best]["log_loss"] + 0.001), None) if best else None
    out["rule"] = dict(fitted=[f for f in ORDER if f in out], passing=passing, best=best, chosen=chosen)
    (OUT / "rule.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))


def confirm(form: str) -> None:
    d = load(); b = dict(loss=d["stored"]["loss"], right=d["stored"]["right"]); r = np.load(OUT / f"{form}_2024.npz")
    for k in ("who_left", "kind", "k", "game", "t"):
        b[k] = r[k]
    out = dict(stored=dict(law=d["stored"]["law"], log_loss=round(float(b["loss"].mean()), 4)), **{form: against(r, b)})
    (OUT / "confirm.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True); FORMS["C0"] = {}
    a = sys.argv[1:]
    if a[0] == "prep":
        prep()
    elif a[0] == "parity":
        parity()
    elif a[0] == "linear":
        linear(int(a[1]))
    elif a[0] == "fit":
        fit(a[1], int(a[2]), float(a[3]) if len(a) > 3 else None)
    elif a[0] == "rule":
        rule()
    elif a[0] == "confirm":
        confirm(a[1])

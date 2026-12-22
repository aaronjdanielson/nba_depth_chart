"""The screen: which signals the chart has never used still tell something about the starting five? Seasons to 2023-24 only.

    signals.py <group> [<group> ...]      groups: five halves team report other joint

The base is the recent-play form fitted to 2018-19 .. 2022-23 (base.py). Its weights are held fixed; each signal is added to the utility of
a five with a weight of its own, fitted to the same seasons by maximum likelihood, and scored on 2023-24. All signals are known before the game. extras.py and the scripts after it import this one for the signals.

Kept as the record behind "Every remaining avenue (22 December 2026)" in docs/method.md. It is not part of the spoke: the package
does not import it and the nightly update does not run it. It was written for the package as it stood during the search, before any
input it tests entered it: commit 539151c with experiments/package_21_december.patch. rounds.sh says how to run it."""
import os
import pickle
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, os.environ["DEPTH_CHART_REPO"])
from nba_depth_chart import chart as C, hub  # noqa: E402

OUT = Path(os.environ["DEPTH_CHART_SCRATCH"]); F = C._F
OPS = pickle.loads((OUT / "base.pkl").read_bytes()); assert max(o["season"] for o in OPS) == 2024
FIT = np.array([o["season"] <= 2023 for o in OPS]); GAMES = np.array([o["key"][0] for o in OPS])
CASE = np.array([0 if o["prev"].sum() < 5 else (2 if o["started"][o["prev"]].all() else 1) for o in OPS])         # a starter missing; all there and changed; unchanged
BASE = np.array([-o["lp"][o["y"]] for o in OPS], float)


# ---------------------------------------------------------------- what the hub knows before each game
def team_state():
    g = pd.read_sql("select GAME_ID game_id, GAME_DATE date, HOME_TEAM_ID home, AWAY_TEAM_ID away, HOME_PTS hp, AWAY_PTS ap from games where GAME_ID like '002%' "
                    "and GAME_DATE >= '2018-09-01' and GAME_DATE < '2024-07-01' order by GAME_DATE, GAME_ID", hub.connect("nba"), parse_dates=["date"])
    past = defaultdict(list); out = {}
    for r in g.itertuples(index=False):
        season = 2001 + int(r.game_id[3:5]); now = {}
        for t, home, m in ((int(r.home), 1, r.hp - r.ap), (int(r.away), 0, r.ap - r.hp)):
            h = past[(t, season)]; ms = [x for _, x in h]; run = 0
            for x in ms[::-1]:
                if run == 0 or (x > 0) == (run > 0):
                    run += 1 if x > 0 else -1
                else:
                    break
            now[t] = dict(n=len(h), last=ms[-1] if ms else 0.0, streak=run, win=(sum(x > 0 for x in ms) + 5) / (len(ms) + 10), rest=(r.date - h[-1][0]).days if h else 4, home=home)
            out[(r.game_id, t)] = now[t]
        for t, m in ((int(r.home), r.hp - r.ap), (int(r.away), r.ap - r.hp)):
            past[(t, season)].append((r.date, m))
    return out


def last_games():
    """Per team-game: who was on court when the second half began and when regulation ended, and each player's minutes (from the stints)."""
    half, close, mins = {}, {}, {}
    for season in range(2019, 2025):
        s = hub.stints(season); s = s[s.game_id.str.startswith("002")]
        for name, at, d in (("half", 1441, half), ("close", 2878, close)):
            k = s[(s.start_time <= at) & (s.end_time > at)]
            for key, g in k.groupby(["game_id", "team_id"], sort=False).player_id:
                d[key] = frozenset(int(x) for x in g)
        s = s[s.start_time < 2880]; sec = (s.end_time.clip(upper=2880) - s.start_time).groupby([s.game_id, s.team_id, s.player_id]).sum()
        for (g, t, p), v in sec.items():
            mins.setdefault((g, t), {})[int(p)] = v / 60
    return half, close, mins


def report():
    d = pd.read_sql("select game_id, person_id, status, reason, reason_category from injury_report where game_id like '002%' and game_date < '2024-07-01' and person_id is not null", hub.connect("nba"))
    txt = lambda x: x if isinstance(x, str) else ""                                                                                   # noqa: E731
    return {(r.game_id, int(r.person_id)): (txt(r.status), txt(r.reason_category), txt(r.reason)) for r in d.itertuples(index=False)}


def people():
    d = pd.read_sql("select PERSON_ID, BIRTHDATE, DRAFT_YEAR, DRAFT_NUMBER from player_info", hub.connect("nba")); d["b"] = pd.to_datetime(d.BIRTHDATE, errors="coerce")
    num = lambda x: pd.to_numeric(x, errors="coerce")                                                                              # noqa: E731
    return {int(r.PERSON_ID): (r.b, y, k) for r, y, k in zip(d.itertuples(index=False), num(d.DRAFT_YEAR), num(d.DRAFT_NUMBER))}


STATE = team_state(); HALF, CLOSE, MINS = last_games(); REPORT = report(); PEOPLE = people()


# ---------------------------------------------------------------- per opening: habits so far this season, league shares from the fitted seasons
def first_reserve(o):
    b = np.flatnonzero(~o["prev"]); return int(b[np.argmax(o["feats"][b, F["minutes_long"]])]) if len(b) else None


kept, fills = defaultdict(list), defaultdict(list)
for o, c in zip(OPS, CASE):
    k = (o["key"][1], o["season"]); o["kept"] = list(kept[k]); o["fills"] = list(fills[k]); o["fr"] = first_reserve(o)
    if c > 0:
        kept[k].append(c == 2)
    if len(o["missing"]) == 1 and o["prev"].sum() == 4 and o["fr"] is not None:
        fills[k].append(bool(o["started"][o["fr"]]))
KEPT = np.mean([c == 2 for c, f in zip(CASE, FIT) if f and c > 0]); FILL = np.mean([o["started"][o["fr"]] for o, f in zip(OPS, FIT) if f and len(o["missing"]) == 1 and o["fr"] is not None])
shrunk = lambda x, m, k: (sum(x) + k * m) / (len(x) + k) - m                                                                       # noqa: E731


def age(o):
    out = np.full(len(o["members"]), 26.0)
    for j, p in enumerate(o["members"]):
        b = PEOPLE.get(int(p), (pd.NaT,))[0]
        if not pd.isna(b) and b.year > 1950:
            out[j] = (o["date"] - b).days / 365.25
    return out


def same_run(o):
    """Games in a row, up to the last, with the last game's five (0 when one of them is missing)."""
    if len(o["missing"]) or not len(o["past"]):
        return 0
    s = o["past"][:, o["prev"], 1].sum(1) == 5; return int(len(s) if s.all() else np.argmin(s[::-1]))


def inc(o):
    return o["prev"].astype(float)


def status(o, *names):
    return np.array([REPORT.get((o["key"][0], int(p)), ("",))[0] in names for p in o["members"]], float)


def soon_back(o):
    """1 if every missing starter is out for a reason that usually passes quickly: rest, injury management, illness, a personal matter."""
    def short(p):
        s, cat, why = REPORT.get((o["key"][0], int(p)), ("", "", "")); w = why.lower()
        return cat in ("rest", "personal") or "management" in w or "illness;" in w or "rest" in w.split()
    return float(len(o["missing"]) > 0 and all(short(p) for p in o["missing"]))


# ---------------------------------------------------------------- signals: (C, k) for every five of the opening
def fives_before(o):
    """[(row of the five, games it started, games all five could play, decayed starts)] for every five of an earlier game of this season that can play tonight."""
    Z = C.fives(len(o["prev"])); av, st = o["past"][..., 0], o["past"][..., 1]; seen = defaultdict(list)
    for g in np.flatnonzero(st.sum(1) == 5) if len(st) else []:
        seen[tuple(np.flatnonzero(st[g]))].append(g)
    return [(int(np.flatnonzero(Z[:, list(s)].sum(1) == 5)[0]), len(gs), int(av[:, list(s)].all(1).sum()), float(np.exp(-(len(st) - 1 - np.array(gs)) / 10).sum()), s) for s, gs in seen.items()]


def memory(o, value):
    f = np.zeros(len(o["lp"])); last = tuple(np.flatnonzero(o["prev"]))
    for row, n, could, dec, s in fives_before(o):
        f[row] = value(n, could, dec, s == last and len(last) == 5)
    return f[:, None]


def players(*xs):
    """Player inputs, summed over the five."""
    return lambda o: C.fives(len(o["prev"])) @ np.stack([np.asarray(x(o), float) for x in xs], axis=-1)


def changes(o, test):
    Z = C.fives(len(o["prev"])); dropped = o["prev"].sum() - Z @ inc(o); return test(dropped).astype(float)[:, None]


def composition(o, height=False):
    if o["prev"].sum() + len(o["missing"]) != 5:
        return np.zeros((len(o["lp"]), 1))
    before = C.build(np.concatenate([o["roles"][o["prev"]], o["missing_roles"]])).sum(0); d = C.fives(len(o["prev"])) @ C.build(o["roles"]) - before
    return -(d[:, 2:] ** 2 if height else (d[:, :2] ** 2).sum(1, keepdims=True))


def pair_starts(o):
    """How much more often two players started together than apart from each other, over the season's games both could play."""
    av, st = o["past"][..., 0].astype(float), o["past"][..., 1].astype(float); n = av.shape[1]
    both = av.T @ av; b = np.maximum(both, 1); W = ((st.T @ st) / b - (st.T @ av) * (av.T @ st) / b ** 2) * both / (both + 5); np.fill_diagonal(W, 0.0)
    return C.pair_sums(W[..., None]) if len(av) else np.zeros((len(o["lp"]), 1))


def at_last(o, d):
    return np.array([int(p) in d.get((o["prev_game"], o["key"][1]), ()) for p in o["members"]], float)


def there_last(o):
    return o["past"][-1, :, 0].astype(float) if len(o["past"]) else np.zeros(len(o["prev"]))


def last_minutes(o):
    m = MINS.get((o["prev_game"], o["key"][1]), {}); return there_last(o) * (np.array([m.get(int(p), 0.0) for p in o["members"]]) - o["feats"][:, F["minutes_long"]]) / 10


def meeting(o):
    """Started this season's last meeting with tonight's opponent, less the share of the season's games started; 0 if not available then."""
    out = np.zeros(len(o["prev"])); d = MEET.get((o["key"][1], o["opponent"], o["season"]), [])
    d = [x for x in d if x[0] < o["date"]]
    if d:
        _, st, av = d[-1]
        for j, p in enumerate(o["members"]):
            if int(p) in av:
                out[j] = (int(p) in st) - o["feats"][j, F["local_rate"]]
    return out


MEET = defaultdict(list)
for o in OPS:
    MEET[(o["key"][1], o["opponent"], o["season"])].append((o["date"], {int(p) for p in o["members"][o["started"]]}, {int(p) for p in o["members"]}))
S = lambda o: STATE[o["key"]]                                                                                                       # noqa: E731
late = lambda o: max(0.0, (S(o)["n"] - 50) / 32)                                                                                    # noqa: E731
losing = lambda o: float(S(o)["win"] < 0.4)                                                                                         # noqa: E731
young = lambda o: np.clip((25 - age(o)) / 5, -1, 1)                                                                                 # noqa: E731


def fr_times(o, v):
    x = np.zeros(len(o["prev"]))
    if len(o["missing"]) and o["fr"] is not None:
        x[o["fr"]] = v
    return x


def drafted(o):
    out = np.zeros(len(o["prev"]))
    for j, p in enumerate(o["members"]):
        _, y, k = PEOPLE.get(int(p), (None, np.nan, np.nan)); out[j] = float(not np.isnan(y) and o["season"] - 1 - y <= 1 and k <= 14)
    return out


def start_run(o):
    out = np.zeros(len(o["prev"])); av, st = o["past"][..., 0], o["past"][..., 1]
    for j in np.flatnonzero(o["prev"]):
        s = st[av[:, j], j]; out[j] = np.log1p(len(s) if s.all() else np.argmin(s[::-1])) if len(s) else 0.0
    return out


SIGNALS = {
    "five": {
        "this five has started before (log count)": lambda o: memory(o, lambda n, c, d, last: np.log1p(n)),
        "... share of the games all five could play": lambda o: memory(o, lambda n, c, d, last: n / (c + 1)),
        "... only fives other than the last game's": lambda o: memory(o, lambda n, c, d, last: 0.0 if last else n / (c + 1)),
        "keeps every starter who can play": lambda o: changes(o, lambda d: d == 0),
        "two or more changes": lambda o: changes(o, lambda d: d >= 2),
        "same make-up as the last five (guards, bigs)": composition,
        "same height as the last five": lambda o: composition(o, True),
        "pairs that start together, or for each other": pair_starts,
    },
    "halves": {
        "started the last game's second half, not its first": players(lambda o: (1 - inc(o)) * at_last(o, HALF)),
        "started its first half, not its second": players(lambda o: inc(o) * there_last(o) * (1 - at_last(o, HALF))),
        "both of these": players(lambda o: (1 - inc(o)) * at_last(o, HALF), lambda o: inc(o) * there_last(o) * (1 - at_last(o, HALF))),
        "on court at the last game's end (starter, reserve)": players(lambda o: inc(o) * at_last(o, CLOSE), lambda o: (1 - inc(o)) * at_last(o, CLOSE)),
        "last game's minutes against average (starter, reserve)": players(lambda o: inc(o) * last_minutes(o), lambda o: (1 - inc(o)) * last_minutes(o)),
    },
    "team": {
        "starters after a loss": players(lambda o: inc(o) * (S(o)["last"] < 0)),
        "starters x last margin": players(lambda o: inc(o) * np.clip(S(o)["last"], -30, 30) / 10),
        "starters x losing streak": players(lambda o: inc(o) * min(max(-S(o)["streak"], 0), 6) / 3),
        "starters x winning streak": players(lambda o: inc(o) * min(max(S(o)["streak"], 0), 6) / 3),
        "starters x second night in a row": players(lambda o: inc(o) * (S(o)["rest"] == 1)),
        "starters x games in a row with this five": players(lambda o: inc(o) * np.log1p(same_run(o))),
        "starters x team's habit of keeping its five": players(lambda o: inc(o) * shrunk(o["kept"], KEPT, 10)),
        "starters x late season": players(lambda o: inc(o) * late(o)),
        "starters x late season, losing team": players(lambda o: inc(o) * late(o) * losing(o)),
        "young players x late season, losing team": players(lambda o: young(o) * late(o) * losing(o)),
        "young players": players(young),
    },
    "report": {
        "listed questionable or doubtful, can play (starter, reserve)": players(lambda o: inc(o) * status(o, "Questionable", "Doubtful"), lambda o: (1 - inc(o)) * status(o, "Questionable", "Doubtful")),
        "listed probable, can play (starter, reserve)": players(lambda o: inc(o) * status(o, "Probable"), lambda o: (1 - inc(o)) * status(o, "Probable")),
        "listed available (starter, reserve)": players(lambda o: inc(o) * status(o, "Available"), lambda o: (1 - inc(o)) * status(o, "Available")),
        "back from an absence and still listed": players(lambda o: (o["feats"][:, F["returning"]] > 0) * status(o, "Questionable", "Doubtful", "Probable", "Available")),
        "first reserve, starter out for rest or illness": players(lambda o: fr_times(o, soon_back(o))),
        "first reserve x team's habit of starting him": players(lambda o: fr_times(o, shrunk(o["fills"], FILL, 3))),
        "first reserve": players(lambda o: fr_times(o, 1.0)),
    },
    "other": {
        "started the last meeting with this opponent": players(meeting),
        "a lottery pick of the last two drafts": players(drafted),
        "starts in a row (starters)": players(start_run),
    },
}
JOINT = [("halves", "both of these"), ("halves", "last game's minutes against average (starter, reserve)"), ("team", "starters x last margin"),
         ("team", "starters x winning streak"), ("five", "same height as the last five"), ("five", "this five has started before (log count)"),
         ("report", "listed questionable or doubtful, can play (starter, reserve)")]


# ---------------------------------------------------------------- fit the new weight(s), the rest held fixed; score 2023-24
def tilt(X, ridge=0.01, steps=30):
    ix = [i for i in np.flatnonzero(FIT) if X[i] is not None]; b = np.zeros(next(X[i].shape[1] for i in ix))
    for _ in range(steps):
        g, H = ridge * b, ridge * np.eye(len(b))
        for i in ix:
            f = X[i]; u = OPS[i]["lp"] + f @ b; p = np.exp(u - u.max()); p /= p.sum(); m = p @ f; g = g + m - f[OPS[i]["y"]]; H = H + (f * p[:, None]).T @ f - np.outer(m, m)
        d = np.linalg.solve(H, g); d *= min(1.0, 3.0 / np.abs(d).max()); b = b - d
        if np.abs(d).max() < 1e-5:
            break
    new = BASE.copy(); right = np.zeros(len(OPS))
    for i, o in enumerate(OPS):
        u = o["lp"] if X[i] is None else o["lp"] + X[i] @ b
        new[i] = np.logaddexp.reduce(u) - u[o["y"]]; right[i] = float(np.argmax(u) == o["y"]) - float(np.argmax(o["lp"]) == o["y"])
    return b, new - BASE, right


def interval(d, keep, n=2000, seed=0):
    rng = np.random.default_rng(seed); ug, inv = np.unique(GAMES[~FIT], return_inverse=True); d, keep = d[~FIT], keep[~FIT]
    a = np.bincount(inv, weights=d * keep, minlength=len(ug)); m = np.bincount(inv, weights=keep.astype(float), minlength=len(ug)); pick = rng.integers(0, len(ug), size=(n, len(ug)))
    return np.quantile(a[pick].sum(1) / np.maximum(m[pick].sum(1), 1), [0.05, 0.95])


def show(name, X):
    X = [None if x is None or np.ptp(x, axis=0).max() == 0 else np.asarray(x, np.float32) for x in X]; b, d, right = tilt(X); te = ~FIT; lo, hi = interval(d, np.ones(len(d), bool))
    by = "  ".join(f"{d[te & (CASE == c)].mean():+.4f}" for c in (0, 1, 2)); used = np.mean([X[i] is not None for i in np.flatnonzero(te)])
    print(f"{name:62s} {d[te].mean():+.4f} [{lo:+.4f}, {hi:+.4f}] | {by} | {100 * right[te].mean():+5.2f} | {d[FIT].mean():+.4f} | {100 * used:3.0f}% | " + ", ".join(f"{v:+.2f}" for v in b), flush=True)
    return d


if __name__ == "__main__":
    print(f"base loss 2023-24 {BASE[~FIT].mean():.4f}; missing {BASE[~FIT & (CASE == 0)].mean():.4f}, changed {BASE[~FIT & (CASE == 1)].mean():.4f}, unchanged {BASE[~FIT & (CASE == 2)].mean():.4f}"
          f"; five kept when all there {KEPT:.3f}, first reserve starts for one missing {FILL:.3f} (fitted seasons)")
    print(f"{'signal':62s} {'2023-24':>7s} {'[90%]':>18s} | {'missing':>7s} {'changed':>8s} {'unchanged':>9s} | right | fitted  | used | weight(s)")
    for group in sys.argv[1:]:
        if group == "joint":
            parts = [SIGNALS[g][n] for g, n in JOINT]; show(f"all {len(JOINT)} of the joint list together", [np.concatenate([p(o) for p in parts], axis=1).astype(np.float32) for o in OPS]); continue
        for name, fn in SIGNALS[group].items():
            show(name, [fn(o) for o in OPS])

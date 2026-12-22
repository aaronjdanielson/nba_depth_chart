"""Confirm a chosen form once on a later season (who could play corrected throughout).

    confirm.py base <end> <fit through> <score>                     the recent-play form, the code's own constants: chart.fit, chart.score
    confirm.py form <end> <fit through> <score> [setting=value ...] FORM (inputs) with those constants, from BASE's weights by name

<end>: walk the games before this date. <fit through>, <score>: seasons by their second year (2024 is 2023-24). Writes
confirm_<mode>_<score>.pkl to DEPTH_CHART_SCRATCH: per opening of the scored season its key, log loss, whether the most likely five is right, and its case
(0 a starter of the last game missing, 1 all there and the five changed, 2 unchanged).

Kept as the record behind "Every remaining avenue (22 December 2026)" in docs/method.md. It is not part of the spoke: the package
does not import it and the nightly update does not run it. It was written for the package as it stood during the search, before any
input it tests entered it: commit 539151c with experiments/package_21_december.patch. rounds.sh says how to run it."""
import os
import pickle
import sys
import time
from collections import defaultdict

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fit as lab2  # noqa: E402
from nba_depth_chart import chart as C, history as H, hub, replacement as R  # noqa: E402
from nba_depth_chart.build import Inputs  # noqa: E402

t0 = time.time(); say = lambda *a: print(f"[{time.time() - t0:5.0f}s]", *a, flush=True)                                        # noqa: E731
mode, END, FIT, SCORE = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]); settings = dict(a.split("=") for a in sys.argv[5:])
assert mode in ("base", "form") and SCORE == FIT + 1 and END <= f"{SCORE}-07-01", "one season after the fit, and nothing after it"
HIST = dict(tau_short="TAU_SHORT", tau_long="TAU_LONG", prior_games_player="PRIOR_GAMES", pair_season="PAIR_SEASON", near_step="NEAR_STEP",
            game_score_minutes="GAME_SCORE_MINUTES", plus_minus_minutes="PLUS_MINUS_MINUTES")
REPL = dict(prior_openings="PRIOR_OPENINGS", prior_games="PRIOR_GAMES", apart_s="APART_S", core="CORE", context_fade="CONTEXT_FADE", context_prior="CONTEXT_PRIOR",
            back_games="BACK_GAMES", back_prior="BACK_PRIOR")
slow, fast = H.SLOW, H.FAST
for k, v in settings.items():
    if k in HIST:
        setattr(H, HIST[k], float(v))
    elif k in REPL:
        setattr(R, REPL[k], int(v) if k in ("core", "back_games") else float(v))
    elif k == "slow":
        slow = float(v)
    elif k == "fast":
        fast = float(v)
    else:
        raise SystemExit(f"unknown setting {k}")
H.PAIR_DECAY = np.array([slow if H.PAIR_FADE[n] == H.SLOW else fast for n in H.PAIR_STATS])
rows, _ = Inputs.read(END).walk(True); ops = C.openings(rows); say(f"walked to {END}: {len(rows)} rows, {len(ops)} openings, seasons {sorted({o.season for o in ops})}")
assert max(o.season for o in ops) == SCORE
F = C._F; by = {(r.game_id, r.team_id): r for r in rows}; last, prev_game = {}, {}
for r in rows:                                                                                  # the team's previous complete game this season
    k = (r.team_id, r.season); prev_game[(r.game_id, r.team_id)] = last.get(k)
    if r.started is not None and int(r.started.sum()) == 5:
        last[k] = r.game_id
base = []
for o in ops:
    r = by[o.key]; a = np.flatnonzero(r.available); prev_all = r.feats[:, F["prev_started"]] > 0
    base.append(dict(members=r.members[a], prev=prev_all[a], past=r.past[:, a], missing=r.members[prev_all & ~r.available], missing_roles=r.roles[prev_all & ~r.available],
                     prev_game=prev_game[o.key]))
del rows, by
CASE = np.array([0 if b["prev"].sum() < 5 else (2 if o.started[b["prev"]].all() else 1) for o, b in zip(ops, base)])
keep = [i for i, o in enumerate(ops) if o.season == SCORE]


def save(loss, right, keys, extra=None):
    at = {o.key: i for i, o in enumerate(ops)}
    out = dict(keys=list(keys), loss=np.asarray(loss), right=np.asarray(right), case=np.array([CASE[at[k]] for k in keys]), settings=settings, **(extra or {}))
    pickle.dump(out, open(f"{lab2.R1}/confirm_{mode}_{SCORE}.pkl", "wb"))
    say(f"{mode}: {SCORE - 1}-{SCORE % 100:02d} log loss {np.mean(loss):.6f}, most likely five right {100 * np.mean(right):.2f}% ({len(loss)} openings)")


if mode == "base":
    chart = C.fit([o for o in ops if o.season <= FIT]); say("fitted", chart.report)
    test = [ops[i] for i in keep]; d = C.score(chart, test); save(d["loss"], d["exact"], [o.key for o in test], dict(report=chart.report))
    raise SystemExit

# ---------------------------------------------------------------- the last game's inputs (as signals.py and extras.py)
g = pd.read_sql("select GAME_ID game_id, GAME_DATE date, HOME_TEAM_ID home, AWAY_TEAM_ID away, HOME_PTS hp, AWAY_PTS ap from games where GAME_ID like '002%' "
                "and GAME_DATE >= '2018-09-01' and GAME_DATE < ? order by GAME_DATE, GAME_ID", hub.connect("nba"), params=(END,), parse_dates=["date"])
margins, LAST = defaultdict(list), {}
for x in g.itertuples(index=False):
    season = 2001 + int(x.game_id[3:5])
    for t, m in ((int(x.home), x.hp - x.ap), (int(x.away), x.ap - x.hp)):
        h = margins[(t, season)]; LAST[(x.game_id, t)] = h[-1] if h else 0.0
    for t, m in ((int(x.home), x.hp - x.ap), (int(x.away), x.ap - x.hp)):
        margins[(t, season)].append(m)
HALF, MINS = {}, {}
for season in sorted({o.season for o in ops}):
    s = hub.stints(season); s = s[s.game_id.str.startswith("002")]
    k = s[(s.start_time <= 1441) & (s.end_time > 1441)]
    for key, p in k.groupby(["game_id", "team_id"], sort=False).player_id:
        HALF[key] = frozenset(int(v) for v in p)
    s = s[s.start_time < 2880]; sec = (s.end_time.clip(upper=2880) - s.start_time).groupby([s.game_id, s.team_id, s.player_id]).sum()
    for (gid, t, p), v in sec.items():
        MINS.setdefault((gid, t), {})[int(p)] = v / 60
say("stints and margins read")


def extras_of(o, b):
    inc = b["prev"].astype(float); n = len(inc); team = o.key[1]
    there = b["past"][-1, :, 0].astype(float) if len(b["past"]) else np.zeros(n)
    half = HALF.get((b["prev_game"], team), frozenset()); at_half = np.array([int(p) in half for p in b["members"]], float)
    m = MINS.get((b["prev_game"], team), {}); lm = there * (np.array([m.get(int(p), 0.0) for p in b["members"]]) - o.feats[:, F["minutes_long"]]) / 10
    av, st = b["past"][..., 0], b["past"][..., 1]; run = np.zeros(n)
    for j in np.flatnonzero(b["prev"]):
        x = st[av[:, j], j]; run[j] = np.log1p(len(x) if x.all() else np.argmin(x[::-1])) if len(x) else 0.0
    P = np.stack([(1 - inc) * at_half, inc * there * (1 - at_half), inc * lm, (1 - inc) * lm, inc * np.clip(LAST.get(o.key, 0.0), -30, 30) / 10, run], axis=1)
    Z = C.fives(n); height = np.zeros(len(Z))
    if b["prev"].sum() + len(b["missing"]) == 5:
        before = C.build(np.concatenate([o.roles[b["prev"]], b["missing_roles"]])).sum(0); height = -((Z @ C.build(o.roles))[:, 2] - before[2]) ** 2
    memory = np.zeros(len(Z)); seen = defaultdict(int)
    for gm in (np.flatnonzero(st.sum(1) == 5) if len(st) else []):
        seen[tuple(np.flatnonzero(st[gm]))] += 1
    for five, cnt in seen.items():
        memory[np.flatnonzero(Z[:, list(five)].sum(1) == 5)[0]] = np.log1p(cnt)
    return dict(key=o.key, P=P.astype(np.float32), G=np.stack([height, memory], axis=1).astype(np.float32))


ex = dict(player=["promoted_half", "pulled_half", "minutes_starter", "minutes_reserve", "margin_starter", "start_run"], five=["height", "memory"],
          extras=[extras_of(o, b) for o, b in zip(ops, base)])
del base; say("inputs made")
want = os.environ["FORM"].split(); w0 = pickle.loads(open(f"{lab2.R1}/{os.environ['BASE']}.pkl", "rb").read())
out = lab2.run(f"confirm_fit_{SCORE}", want, ops, ex, w0=dict(zip(w0["names"], w0["w"])), maxiter=6000, quiet=True, fit_through=FIT, test_season=SCORE)
say(f"fitted to {FIT - 1}-{FIT % 100:02d} and before: penalised loss {out['fit_loss']:.7f}, converged {out['converged']} ({out['nit']} steps)")
save(out["loss"], out["right"], out["keys"], dict(w=out["w"], names=out["names"], fit_loss=out["fit_loss"], converged=out["converged"]))

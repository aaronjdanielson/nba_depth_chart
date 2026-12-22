"""The chart's fixed numbers. Each run changes some of them, walks 2018-19 .. 2023-24 again (who could play corrected),
remakes the openings and the last-game minutes inputs, refits a form from the weights of BASE (by name: inputs BASE lacks start at
zero), and scores 2023-24. Writes <name>.pkl to DEPTH_CHART_SCRATCH, as fit.py does.

    FORM="inputs ..." BASE=<pkl name> tune.py <name> [setting=value ...]

settings: tau_short tau_long prior_games_player slow fast pair_season near_step game_score_minutes plus_minus_minutes (history.py);
          prior_openings prior_games apart_s core context_fade context_prior back_games back_prior (replacement.py); slow and fast change the fades of the pair counts only.

Kept as the record behind "Every remaining avenue (22 December 2026)" in docs/method.md. It is not part of the spoke: the package
does not import it and the nightly update does not run it. It was written for the package as it stood during the search, before any
input it tests entered it: commit 539151c with experiments/package_21_december.patch. rounds.sh says how to run it."""
import gc
import os
import pickle
import resource
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fit as lab  # noqa: E402
from nba_depth_chart import chart as C, history as H, replacement as R  # noqa: E402
from nba_depth_chart.build import Inputs  # noqa: E402

t0 = time.time(); name = sys.argv[1]; settings = dict(a.split("=") for a in sys.argv[2:])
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
rows, _ = Inputs.read("2024-07-01").walk(True); ops = C.openings(rows); del rows, _; gc.collect(); walked = time.time() - t0
ex = pickle.loads(open(os.environ.get("EXTRAS", f"{lab.R1}/extras.pkl"), "rb").read()); last = pickle.loads(open(f"{lab.R1}/lastmin.pkl", "rb").read())
assert [o.key for o in ops] == [e["key"] for e in ex["extras"]] == [x["key"] for x in last]
xp = {p: k for k, p in enumerate(ex["player"])}; ml = C._F["minutes_long"]; prev = C.PRIORITY.index("prev_started")
for o, e, x in zip(ops, ex["extras"], last):                                                    # the last game's minutes against the (new) long average
    d = x["there"] * (x["minutes"] - o.feats[:, ml]) / 10; inc = o.prior[:, prev]
    e["P"][:, xp["minutes_starter"]] = inc * d; e["P"][:, xp["minutes_reserve"]] = (1 - inc) * d
want = os.environ["FORM"].split(); base = pickle.loads(open(f"{lab.R1}/{os.environ['BASE']}.pkl", "rb").read())
out = lab.run(name, want, ops, ex, w0=dict(zip(base["names"], base["w"])), maxiter=4000, quiet=True)
print(f"{name} {settings}: 2023-24 loss {out['loss'].mean():.6f} (base {base['loss'].mean():.6f}, {out['loss'].mean() - base['loss'].mean():+.6f}), fit "
      f"{out['fit_loss']:.7f} ({out['fit_loss'] - base['fit_loss']:+.7f}), converged {out['converged']} ({out['nit']} steps); walk {walked:.0f}s, all {time.time() - t0:.0f}s, "
      f"peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30:.1f} GB", flush=True)

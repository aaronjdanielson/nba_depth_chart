"""Round 1: the last-game signals as inputs, for every opening of 2018-19 .. 2023-24 (who could play corrected). Player inputs are
columns beside the chart's own (one row per available player); five inputs are one number per five. Written to extras.pkl in DEPTH_CHART_SCRATCH.

Kept as the record behind "Every remaining avenue (22 December 2026)" in docs/method.md. It is not part of the spoke: the package
does not import it and the nightly update does not run it. It was written for the package as it stood during the search, before any
input it tests entered it: commit 539151c with experiments/package_21_december.patch. rounds.sh says how to run it."""
import os
import pickle
import sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import signals as A  # noqa: E402

PLAYER = {
    "promoted_half": lambda o: (1 - A.inc(o)) * A.at_last(o, A.HALF),                     # started the last game's second half, not its first
    "pulled_half": lambda o: A.inc(o) * A.there_last(o) * (1 - A.at_last(o, A.HALF)),    # started its first half, not its second
    "minutes_starter": lambda o: A.inc(o) * A.last_minutes(o),                           # last game's minutes less the long average, / 10
    "minutes_reserve": lambda o: (1 - A.inc(o)) * A.last_minutes(o),
    "margin_starter": lambda o: A.inc(o) * np.clip(A.S(o)["last"], -30, 30) / 10,        # the last game's margin, for its starters
    "streak_starter": lambda o: A.inc(o) * min(max(A.S(o)["streak"], 0), 6) / 3,         # wins in a row, for the last game's starters
    "start_run": A.start_run,                                                            # log(1 + starts in a row), the last game's starters
    "closer_starter": lambda o: A.inc(o) * A.at_last(o, A.CLOSE),                        # on court at the end of the last game
    "closer_reserve": lambda o: (1 - A.inc(o)) * A.at_last(o, A.CLOSE),
}
FIVE = {
    "height": lambda o: A.composition(o, True)[:, 0],                                    # -(height of the five less the last five's)^2
    "makeup": lambda o: A.composition(o)[:, 0],                                          # -(guards less the last five's)^2 - (bigs ...)^2
    "memory": lambda o: A.memory(o, lambda n, c, d, last: np.log1p(n))[:, 0],            # log(1 + times this five started this season)
}
out = [dict(key=o["key"], P=np.stack([f(o) for f in PLAYER.values()], 1).astype(np.float32), G=np.stack([f(o) for f in FIVE.values()], 1).astype(np.float32)) for o in A.OPS]
pickle.dump(dict(player=list(PLAYER), five=list(FIVE), extras=out, case=A.CASE), open(os.path.join(os.environ["DEPTH_CHART_SCRATCH"], "extras.pkl"), "wb"))
print("openings", len(out), "player inputs", list(PLAYER), "five inputs", list(FIVE))

"""For every opening of 2018-19 .. 2023-24 (who could play corrected), each available player's minutes in the team's last complete
game and whether they were available for it, so the last-game minutes inputs can be remade when the minutes clock changes (tune.py).
Written to lastmin.pkl in DEPTH_CHART_SCRATCH, in the order of ops.pkl.

Kept as the record behind "Every remaining avenue (22 December 2026)" in docs/method.md. It is not part of the spoke: the package
does not import it and the nightly update does not run it. It was written for the package as it stood during the search, before any
input it tests entered it: commit 539151c with experiments/package_21_december.patch. rounds.sh says how to run it."""
import os
import pickle
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import signals as A  # noqa: E402

out = []
for o in A.OPS:
    m = A.MINS.get((o["prev_game"], o["key"][1]), {}); there = A.there_last(o)
    out.append(dict(key=o["key"], there=there.astype(np.float32), minutes=(there * np.array([m.get(int(p), 0.0) for p in o["members"]])).astype(np.float32)))
    chk = there * (out[-1]["minutes"] - o["feats"][:, A.F["minutes_long"]]) / 10
    assert np.allclose(chk, A.last_minutes(o), atol=1e-4)
pickle.dump(out, open(os.path.join(os.environ["DEPTH_CHART_SCRATCH"], "lastmin.pkl"), "wb"))
print("openings", len(out))

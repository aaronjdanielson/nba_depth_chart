"""A pair form of the five's memory, beside extras_d.pkl: pair_starts, the sum over the ten pairs of a five of how much more
often the two started together than apart, over this season's games both could play (signals.pair_starts). Written to extras_e.pkl.

Kept as the record behind "Every remaining avenue (22 December 2026)" in docs/method.md. It is not part of the spoke: the package
does not import it and the nightly update does not run it. It was written for the package as it stood during the search, before any
input it tests entered it: commit 539151c with experiments/package_21_december.patch. rounds.sh says how to run it."""
import os
import pickle
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import signals as A  # noqa: E402

ex = pickle.loads(open(os.path.join(os.environ["DEPTH_CHART_SCRATCH"], "extras_d.pkl"), "rb").read()); assert [o["key"] for o in A.OPS] == [e["key"] for e in ex["extras"]]
for o, e in zip(A.OPS, ex["extras"]):
    e["G"] = np.concatenate([e["G"], A.pair_starts(o).astype(np.float32)], axis=1)
ex["five"] = ex["five"] + ["pair_starts"]
pickle.dump(ex, open(os.path.join(os.environ["DEPTH_CHART_SCRATCH"], "extras_e.pkl"), "wb")); print("five inputs", ex["five"])

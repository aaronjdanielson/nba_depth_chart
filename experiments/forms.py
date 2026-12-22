#!/usr/bin/env python3
"""Any form by name: python forms.py <before> <fit_to> <scored> "<form>" ...   a form is names joined by +; "" is the form of 19 December.

Kept as the record behind Section 9 of docs/theory/depth_chart_theory.pdf. It is not part of the spoke: the package does not
import it and the nightly update does not run it. It was written for the package as it stood at commit 7581c43, before the chosen
inputs entered it, so run it against an export of that commit:

    git archive 7581c43 nba_depth_chart | tar -x -C <folder>
    DEPTH_CHART_REPO=<folder> DEPTH_CHART_SCRATCH=<folder for the cached openings> python <this script> ...
"""
import pickle
import sys
import time
from pathlib import Path

import pair_terms2 as P

before, fit_to, scored = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
t0 = time.time()
cache = P.HERE / f"ops2_to_{before[:4]}.pkl"
if cache.exists():
    ops = pickle.loads(cache.read_bytes())
else:
    ops = P.build_ops(before); cache.write_bytes(pickle.dumps(ops))
print(f"openings {len(ops)}  ({time.time() - t0:.0f}s)", flush=True)
B = P.Bench(ops, fit_to, scored, t0)
_, w, n = B.run([])
for f in sys.argv[4:]:
    B.run(f.split("+"), (w, n), refs=[("chosen", ())])

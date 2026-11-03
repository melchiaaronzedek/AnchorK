"""Check every saved output of a cold.py pair directory against FAISS call 0 (score bits, ordered ids).

  python compare_cold.py RUN_DIR [RUN_DIR ...]        writes RUN_DIR/check.json
"""
import json
import os
import sys

import numpy as np

for run in sys.argv[1:]:
    f = np.load(os.path.join(run, "faiss_out.npz")); v = np.load(os.path.join(run, "anchork_out.npz"))
    D0, I0 = f["D"][0], f["I"][0]

    def ok(D, I):
        return bool((D.view(np.uint32) == D0.view(np.uint32)).all() and (I == I0).all())
    r = {"faiss_self": [ok(f["D"][j], f["I"][j]) for j in range(len(f["D"]))],
         "anchork_vs_faiss0": [ok(v["D"][j], v["I"][j]) for j in range(len(v["D"]))]}
    r["all_ok"] = all(r["faiss_self"]) and all(r["anchork_vs_faiss0"])
    r["n_outputs_checked"] = len(r["faiss_self"]) + len(r["anchork_vs_faiss0"])
    json.dump(r, open(os.path.join(run, "check.json"), "w"), indent=1)
    print(run, "all_ok", r["all_ok"], r["n_outputs_checked"])

"""Check each role's 16 saved outputs against FAISS call 0: byte identity (D bits, ordered I) and, for information,
the fraction of rows whose identifier set equals FAISS's. Writes DIR/check.json.

  python compare_native.py RUN_DIR [RUN_DIR ...]
"""
import json
import os
import sys

import numpy as np

ROLES = ("faiss", "anchork", "torch", "cuvs", "faiss16", "cuvs16")

for run in sys.argv[1:]:
    f = np.load(os.path.join(run, "faiss_out.npz")); D0, I0 = f["D"][0], f["I"][0]
    out = {}
    for role in ROLES:
        p = os.path.join(run, f"{role}_out.npz")
        if not os.path.exists(p):
            continue
        z = np.load(p)
        byte = [bool((z["D"][j].view(np.uint32) == D0.view(np.uint32)).all() and (z["I"][j] == I0).all())
                for j in range(len(z["D"]))]
        idset = float((np.sort(z["I"][-1], 1) == np.sort(I0, 1)).all(1).mean())
        out[role] = {"byte_identical_calls": sum(byte), "calls": len(byte), "idset_rows_last": idset}
    json.dump(out, open(os.path.join(run, "check.json"), "w"), indent=1)
    print(run, json.dumps(out))

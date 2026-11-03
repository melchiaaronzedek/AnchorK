"""Food-101 DINOv2: where do the neighbour lists of FAISS on 2 GPUs / PyTorch / cuVS / AnchorK differ from FAISS on
1 GPU? (i) rows whose top-k id set differs, (ii) leave-one-out kNN class votes (k = 10, 20, 50; majority, ties to the
class seen first) that change, (iii) rows with a different photo at the same rank and the same score bits.
Reads $ANCHORK_RESULTS/food101_selfjoin/*.npz; writes knn.json there.  python knn.py
"""
import json
from collections import Counter
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from common import paths  # noqa: E402

import numpy as np  # noqa: E402

R = paths.results("food101_selfjoin")
ids = [l.rstrip("\n").split("\t") for l in open(os.path.join(paths.DATA, "food101", "derived", "ids.tsv"))]
cls = np.array([i[1] for i in ids]); N = len(ids)
L = {m: np.load(f"{R}/{m}.npz") for m in ("faiss", "faiss2", "torch", "cuvs", "anchork")}
D0, I0 = L["faiss"]["D"], L["faiss"]["I"]


def vote(I, k):
    out = np.empty(len(I), dtype=object)
    for r in range(len(I)):
        nb = [j for j in I[r, :k + 1] if j != r][:k]
        c = Counter(cls[nb]); best = max(c.values())
        out[r] = next(cls[j] for j in nb if c[cls[j]] == best)     # tie: the class seen first
    return out


res = {}
for k in (10, 20, 50):
    v_ref = vote(I0, k)
    for m in ("faiss2", "torch", "cuvs", "anchork"):
        I = L[m]["I"]; v = vote(I, k)
        ch = np.nonzero(v != v_ref)[0]
        res.setdefault(m, {})[f"k{k}"] = {"idset_rows_differ": int((np.sort(I[:, :k + 1], 1) != np.sort(I0[:, :k + 1], 1)).any(1).sum()),
                                         "vote_changed": int(len(ch)),
                                         "vote_changed_true_class_ok_ref": int((v_ref[ch] == cls[ch]).sum()),
                                         "vote_changed_true_class_ok_m": int((v[ch] == cls[ch]).sum()),
                                         "examples": [int(x) for x in ch[:50]]}
    print(k, {m: res[m][f"k{k}"]["vote_changed"] for m in res}, flush=True)
# same-score different-photo examples for FAISS 2 GPUs
ex = []
D2, I2 = L["faiss2"]["D"], L["faiss2"]["I"]
for r in np.nonzero((I2[:, :11] != I0[:, :11]).any(1))[0]:
    for p in range(11):
        if I2[r, p] != I0[r, p] and D2[r, p].view(np.uint32) == D0[r, p].view(np.uint32):
            ex.append({"row": int(r), "rank": p, "ref": int(I0[r, p]), "two_gpu": int(I2[r, p]), "score": float(D0[r, p]),
                       "row_class": cls[r], "ref_class": cls[I0[r, p]], "two_gpu_class": cls[I2[r, p]]})
            break
res["same_score_examples_faiss2"] = ex[:400]
res["same_score_examples_count"] = len(ex)
json.dump(res, open(f"{R}/knn.json", "w"), indent=1)
print("same-score examples", len(ex), "cross-class", sum(e["ref_class"] != e["two_gpu_class"] for e in ex))

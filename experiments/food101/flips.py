"""Food-101 deduplication flips: keep-first rule (common/dedup_rules.py) at several thresholds; decisions of FAISS on
2 GPUs / PyTorch / cuVS / AnchorK against FAISS on 1 GPU; swap pairs (a kept by FAISS on 1 GPU, b kept by the other
run) with image paths, classes and whether the two files are byte-identical; rows whose (D, I) differ.
Reads the search.py outputs in $ANCHORK_RESULTS/food101_selfjoin/; writes flips.json there.  python flips.py
"""
import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from common import paths  # noqa: E402

import numpy as np  # noqa: E402

from common.dedup_rules import edges, rule_greedy  # noqa: E402

R = paths.results("food101_selfjoin")
IMG = os.path.join(paths.DATA, "food101", "food-101", "images")
ids = [l.rstrip("\n").split("\t") for l in open(os.path.join(paths.DATA, "food101", "derived", "ids.tsv"))]
N = len(ids)
L = {m: np.load(f"{R}/{m}.npz") for m in ("faiss", "faiss2", "torch", "cuvs", "anchork")}
D0, I0 = L["faiss"]["D"], L["faiss"]["I"]


def sha(i):
    return hashlib.sha256(open(f"{IMG}/{ids[i][2]}", "rb").read()).hexdigest()


out = {"n": N, "rows_DI_differ": {}, "thresholds": {}}
for m in L:
    D, I = L[m]["D"], L[m]["I"]
    out["rows_DI_differ"][m] = int((~((D.view(np.uint32) == D0.view(np.uint32)).all(1) & (I == I0).all(1))).sum())
for t in (0.9, 0.95, 0.98):
    kF = rule_greedy(N, *edges(D0, I0, t))
    rF, cF = edges(D0, I0, t)
    o = np.argsort(rF, kind="stable"); rs, cs = rF[o], cF[o]; ptr = np.searchsorted(rs, np.arange(N + 1))
    res = {"kept_faiss": int(kF.sum())}
    for m in ("faiss2", "torch", "cuvs", "anchork"):
        kM = rule_greedy(N, *edges(L[m]["D"], L[m]["I"], t))
        a_only = np.nonzero(kF & ~kM)[0]; b_only = set(np.nonzero(~kF & kM)[0].tolist())
        swaps = []
        for a in a_only[:400]:
            b = next((int(x) for x in cs[ptr[a]:ptr[a + 1]] if int(x) in b_only), None)
            if b is not None:
                swaps.append({"a": int(a), "b": b, "a_path": ids[a][2], "b_path": ids[b][2], "a_class": ids[a][1],
                              "b_class": ids[b][1], "same_file": sha(a) == sha(b),
                              "cos": float(np.dot(D0[a][:1], [1]))})
        res[m] = {"flipped": int((kF != kM).sum()), "swaps": swaps}
    out["thresholds"][str(t)] = res
    print(t, {m: res[m]["flipped"] for m in ("faiss2", "torch", "cuvs", "anchork")}, flush=True)
print(out["rows_DI_differ"])
json.dump(out, open(f"{R}/flips.json", "w"), indent=1)

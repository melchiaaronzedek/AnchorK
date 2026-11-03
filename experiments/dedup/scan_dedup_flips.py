"""CPU only: DataComp images whose keep / drop decision flips when the same exact deduplication runs with FAISS on two
GPUs (2 shards), cuVS or PyTorch instead of FAISS on one GPU. Keep-first rule at t = 0.9 on the 2M-prefix self-join
(k = 100). A "swap" is a pair (a, b): FAISS on one GPU keeps a and drops b, the other run keeps b and drops a.
Inputs: search.py outputs (--data datacomp --n 2000000, methods faiss, faiss2, cuvs, torch) in
$ANCHORK_RESULTS/datacomp_selfjoin/, the base vectors and the shard metadata (datacomp_meta.py).
Writes swaps.json there.  python scan_dedup_flips.py
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from common import datasets, paths  # noqa: E402
from common.dedup_rules import edges, rule_greedy  # noqa: E402
from datacomp_meta import row_meta  # noqa: E402

T = 0.9
R = paths.results("datacomp_selfjoin")
BASE = os.path.join(datasets.ddir("datacomp"), "base.b32_img.fbin")


def keep_and_edges(tag):
    z = np.load(f"{R}/{tag}.npz")
    r, c = edges(z["D"], z["I"], T)
    return rule_greedy(len(z["D"]), r, c), r, c, len(z["D"])


kF, rF, cF, N = keep_and_edges("faiss")
d = int(np.fromfile(BASE, dtype=np.int32, count=2)[1])
X = np.memmap(BASE, dtype=np.float32, mode="r", offset=8, shape=(N, d))
out = {"rule": f"keep-first, t={T}, k=100, DataComp {N}-row prefix", "methods": {}}
o = np.argsort(rF, kind="stable"); rs, cs = rF[o], cF[o]; ptr = np.searchsorted(rs, np.arange(N + 1))
for tag in ("faiss2", "cuvs", "torch"):
    if not os.path.exists(f"{R}/{tag}.npz"):
        continue
    kM, _, _, _ = keep_and_edges(tag)
    flip = np.nonzero(kF != kM)[0]
    a_only = set(np.nonzero(kF & ~kM)[0].tolist())          # FAISS keeps, method drops
    b_only = set(np.nonzero(~kF & kM)[0].tolist())          # method keeps, FAISS drops
    swaps = []
    for a in sorted(a_only):                                 # pair a with b through a FAISS edge
        cand = [int(b) for b in cs[ptr[a]:ptr[a + 1]] if int(b) in b_only]
        if cand:
            b = cand[0]
            xa, xb = X[a].astype(np.float64), X[b].astype(np.float64)
            swaps.append({"a_faiss_keeps": int(a), "b_other_keeps": b,
                          "cosine": float(xa @ xb / (np.linalg.norm(xa) * np.linalg.norm(xb))),
                          "byte_identical": bool(np.array_equal(X[a], X[b]))})
    out["methods"][tag] = {"flipped": int(len(flip)), "swaps": len(swaps)}
    good = []                                                # metadata for up to 300 swaps with different captions
    for s in swaps[:3000]:
        ma, mb = row_meta(s["a_faiss_keeps"]), row_meta(s["b_other_keeps"])
        if (ma["text"] or "").strip().lower() == (mb["text"] or "").strip().lower():
            continue
        s.update(a_text=ma["text"], b_text=mb["text"], a_url=ma["url"], b_url=mb["url"],
                 a_sha=ma["sha256"], b_sha=mb["sha256"], a_wh=[ma["original_width"], ma["original_height"]])
        good.append(s)
        if len(good) >= 300:
            break
    out["methods"][tag]["examples"] = good
    print(tag, out["methods"][tag]["flipped"], out["methods"][tag]["swaps"], len(good), flush=True)
json.dump(out, open(f"{R}/swaps.json", "w"), indent=1)

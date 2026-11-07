"""Premise (H3): does FAISS's per-row output depend on batch height or on the row's position in the batch?

  python batch_height.py --data deep --metric ip --n 10000000 --out results.json

FAISS 1.8.0 GpuIndexFlat at the reference settings on one GPU. Compared bit for bit, per row (score bits and identifiers):
  large: the 2,048 query rows in one call, against calls of 122, 612 and 1,024 rows and one call with the rows shuffled,
         at K = 10, 100, 1000; one-row calls on the first 64 rows.
  small: the first 512 rows in one call, against calls of 1, 2, 3, 4, 8 rows (first 128 or 129 rows) and 16, 32, 64, 128, 256
         rows (all 512), at K = 10, 100.
rows_with_equal_keys counts the rows that can reveal a routing change: a score-determined row returns the same bytes under
any correct selection. On integer data the keys cannot round, so a byte change there would be a routing change.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from common import datasets  # noqa: E402
import faiss  # noqa: E402


def load(data, metric, n, nq):
    X, Q, _ = datasets.load_l2(data, n, nq, repeat=False) if metric == "l2" else datasets.load(data, n, nq)
    return np.ascontiguousarray(X[:n], dtype=np.float32), np.ascontiguousarray(Q[:nq], dtype=np.float32)


def bits_equal(D0, D):
    return (D0.view(np.uint32) == D.view(np.uint32)).all(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--metric", default="ip", choices=("ip", "l2"))
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--nq", type=int, default=2048)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    X, Q = load(a.data, a.metric, a.n, a.nq)
    res = faiss.StandardGpuResources()
    cfg = faiss.GpuIndexFlatConfig()
    cfg.device = 0
    cfg.useFloat16 = False
    idx = (faiss.GpuIndexFlatIP if a.metric == "ip" else faiss.GpuIndexFlatL2)(res, X.shape[1], cfg)
    idx.add(X)

    def chunks(q, k, h):
        parts = [idx.search(q[s:s + h], k) for s in range(0, len(q), h)]
        return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])

    def same(D0, I0, D, I):
        return int((bits_equal(D0, D) & (I0 == I).all(1)).sum())

    out = {"data": a.data, "metric": a.metric, "n": a.n, "nq": len(Q), "faiss": faiss.__version__, "large": [], "small": []}
    rng = np.random.default_rng(20261107)
    for k in (10, 100, 1000):
        D0, I0 = idx.search(Q, k)
        c = {"k": k, "rows": len(Q), "rows_with_equal_keys": int((D0[:, 1:] == D0[:, :-1]).any(1).sum())}
        D, I = idx.search(Q, k)
        c["repeat_rows_equal"] = same(D0, I0, D, I)
        for h in (122, 612, 1024):
            D, I = chunks(Q, k, h)
            c[f"h{h}_rows_equal"] = same(D0, I0, D, I)
        D, I = chunks(Q[:64], k, 1)
        c["h1_rows_equal_of_64"] = same(D0[:64], I0[:64], D, I)
        p = rng.permutation(len(Q))
        D, I = idx.search(Q[p], k)
        c["shuffled_rows_equal"] = same(D0[p], I0[p], D, I)
        out["large"].append(c)
        print(json.dumps(c), flush=True)
    Qs = Q[:512]
    for k in (10, 100):
        D0, I0 = idx.search(Qs, k)
        for h in (1, 2, 3, 4, 8, 16, 32, 64, 128, 256):
            r = (127 // h + 1) * h if h <= 8 else 512     # whole calls only: a short last call would be another height
            D, I = chunks(Qs[:r], k, h)
            m = len(D)
            c = {"k": k, "h": h, "rows": m, "bits_equal": int(bits_equal(D0[:m], D).sum()), "ids_equal": int((I0[:m] == I).all(1).sum()),
                 "max_abs_diff": float(np.abs(D0[:m] - D).max())}
            out["small"].append(c)
            print(json.dumps(c), flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()

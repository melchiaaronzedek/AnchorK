"""Smoke test on synthetic data (no dataset download): AnchorK must return FAISS 1.8.0 GpuIndexFlat's exact bytes.

  python tests/smoke_test.py [--n 1000000] [--d 96] [--nq 2048]        (one GPU)

Inner product: n random unit vectors in d dimensions with planted exact duplicates (1% of the rows copied over other
rows, and one group of 300 identical rows, so that ties straddle the K-th place for every K tested), queries that
include exact copies of index rows and of the duplicated group. Squared L2: small-integer vectors (values 0..7), where
equal distances are frequent. For K in {1, 10, 100}: build both indexes, three AnchorK calls per K, each compared
with FAISS's output bit for bit (D as uint32 bits, I, order). Exit status 0 when every comparison holds.
"""
import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))


def ip_data(n, d, nq, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, d), dtype=np.float32)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    m = n // 100
    X[rng.choice(n, m, replace=False)] = X[rng.integers(0, n, m)]          # exact duplicates
    g = rng.choice(n, 300, replace=False)
    X[g] = X[g[0]]                                                         # one large tie group
    Q = rng.standard_normal((nq, d), dtype=np.float32)
    Q /= np.linalg.norm(Q, axis=1, keepdims=True)
    Q[: nq // 4] = X[rng.integers(0, n, nq // 4)]                          # queries equal to index rows
    Q[nq // 4: nq // 4 + 16] = X[g[0]]                                     # queries hitting the tie group
    return np.ascontiguousarray(X), np.ascontiguousarray(Q)


def l2_data(n, d, nq, seed=1):
    rng = np.random.default_rng(seed)
    X = rng.integers(0, 8, (n, d)).astype(np.float32)
    Q = rng.integers(0, 8, (nq, d)).astype(np.float32)
    return X, Q


def same(D, I, D0, I0):
    D = np.ascontiguousarray(D, np.float32); D0 = np.ascontiguousarray(D0, np.float32)
    rows = (D.view(np.uint32) == D0.view(np.uint32)).all(1) & (np.asarray(I) == np.asarray(I0)).all(1)
    return int((~rows).sum())


def run(metric, X, Q, ks, ak, faiss):
    d = X.shape[1]
    res = faiss.StandardGpuResources(); cfg = faiss.GpuIndexFlatConfig(); cfg.device = 0; cfg.useFloat16 = False
    fx = (faiss.GpuIndexFlatIP if metric == "ip" else faiss.GpuIndexFlatL2)(res, d, cfg)
    fx.add(X)
    ref = {k: fx.search(Q, k) for k in ks}
    del fx
    idx = ak.index_cpu_to_all_gpus((ak.IndexFlatIP if metric == "ip" else ak.IndexFlatL2)(d), ngpu=1)
    idx.add(X)
    ok = True
    for k in ks:
        D0, I0 = ref[k]
        tied = int((D0[:, 1:] == D0[:, :-1]).any(1).sum())
        for call in range(3):
            t0 = time.perf_counter()
            D, I = idx.search(Q, k)
            dt = time.perf_counter() - t0
            bad = same(D, I, D0, I0)
            ok &= bad == 0
            st = idx.last_stats or {}
            print(f"{metric} K={k:<4} call {call}: rows differing {bad}  ({tied} rows with ties in FAISS's answer; "
                  f"{dt * 1e3:.1f} ms; paths {st.get('rows_by_path')})", flush=True)
    print(f"{metric}: mode {idx.mode}, calibration ok {[c.get('ok') for c in (idx.calibration or [])]}", flush=True)
    return ok and idx.mode == "anchork"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1_000_000)
    ap.add_argument("--d", type=int, default=96)
    ap.add_argument("--nq", type=int, default=2048)
    a = ap.parse_args()
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    import faiss
    import anchork as ak
    assert torch.cuda.is_available(), "the smoke test needs a GPU"
    ks = (1, 10, 100)
    ok = run("ip", *ip_data(a.n, a.d, a.nq), ks, ak, faiss)
    ok &= run("l2", *l2_data(a.n, 128, a.nq), ks, ak, faiss)
    print("SMOKE TEST", "PASSED" if ok else "FAILED", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

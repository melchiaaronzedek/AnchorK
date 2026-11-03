"""Exact self-join (every row a query, top k) with one method per process; saves D / I for the flip analyses.

  python search.py --method {faiss,faiss2,torch,anchork}        (faiss2 = FAISS IndexShards over 2 GPUs)
  python search.py --method cuvs                                (environment with cuVS)
  --data food101 (default; DINOv2 Food-101) or datacomp --n 2000000 (DataComp prefix, dedup flip analysis)
Writes OUT/<method>.npz (D, I) and OUT/<method>.json (time); OUT defaults to $ANCHORK_RESULTS/<data>_selfjoin.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from common import datasets, paths, util  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=("faiss", "faiss2", "torch", "cuvs", "anchork"))
    ap.add_argument("--data", default="food101")
    ap.add_argument("--n", type=int, default=None, help="index rows (default: all)")
    ap.add_argument("--k", type=int, default=100)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = a.out or paths.results(f"{a.data}_selfjoin")
    os.makedirs(out, exist_ok=True)
    X, _, _ = datasets.load(a.data, a.n or (1 << 62), 1)
    X = np.ascontiguousarray(X, np.float32)
    n, d = X.shape
    t0 = time.perf_counter()
    if a.method == "cuvs":
        import cupy as cp
        from cuvs.neighbors import brute_force
        idx = brute_force.build(cp.asarray(X), metric="inner_product")
        D, I = brute_force.search(idx, cp.asarray(X), a.k)
        D, I = cp.asnumpy(cp.asarray(D)), cp.asnumpy(cp.asarray(I)).astype(np.int64)
    elif a.method == "torch":
        import torch
        torch.backends.cuda.matmul.allow_tf32 = False
        Xd = torch.from_numpy(X).cuda()
        Ds, Is = [], []
        for b in range(0, n, 8192):
            v, i = torch.topk(Xd[b:b + 8192] @ Xd.T, a.k, dim=1)
            Ds.append(v.cpu().numpy()); Is.append(i.cpu().numpy())
        D, I = np.concatenate(Ds), np.concatenate(Is)
    else:
        import torch
        torch.backends.cuda.matmul.allow_tf32 = False
        import faiss
        keep = []
        if a.method == "faiss":
            idx, res = util.faiss_gpu_index("ip", int(d), X); keep.append(res)
        elif a.method == "faiss2":
            idx = faiss.IndexShards(int(d), True, True)
            for g in range(2):
                r = faiss.StandardGpuResources(); c = faiss.GpuIndexFlatConfig(); c.device = g
                ix = faiss.GpuIndexFlatIP(r, int(d), c); keep += [r, ix]; idx.add_shard(ix)
            idx.add(X)
        else:
            ak = util.load_anchork()
            idx = ak.index_cpu_to_all_gpus(ak.IndexFlatIP(int(d)), ngpu=1); idx.add(X)
        Ds, Is = [], []
        for b in range(0, n, 16384):
            Db, Ib = idx.search(np.ascontiguousarray(X[b:b + 16384]), a.k)
            Ds.append(np.asarray(Db)); Is.append(np.asarray(Ib))
        D, I = np.concatenate(Ds), np.concatenate(Is).astype(np.int64)
    dt = time.perf_counter() - t0
    np.savez(f"{out}/{a.method}.npz", D=np.ascontiguousarray(D, np.float32), I=I)
    json.dump({"method": a.method, "n": int(n), "d": int(d), "k": a.k, "seconds": dt}, open(f"{out}/{a.method}.json", "w"))
    print(a.method, n, d, round(dt, 1), "s", flush=True)


if __name__ == "__main__":
    main()

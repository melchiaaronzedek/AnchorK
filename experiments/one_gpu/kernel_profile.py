"""Where the time of one search call goes: torch.profiler (CUPTI) plus AnchorK's own synchronised phases.

  python kernel_profile.py --data deep --n 10000000 --nq 512 --qoff 4096 --k 10 --out OUT.json [--set GRAPH_REF=False]

Per K: build + first call (untimed), 8 warm calls, 3 calls with PROFILE = True (phases synchronised: last_stats
h2d / quantize / score / select / rescore / assemble / fallback / tdtr_*), 2 calls under torch.profiler with PROFILE
= False (the timed configuration): per-kernel GPU time, launches, host API calls, GPU busy time (union of kernel and
copy intervals) against the call's wall time. Every profiled call is compared byte for byte with FAISS 1.8.0
(computed first in the same process). --set NAME=VALUE changes a package setting (VALUE a Python literal).
"""
import argparse
import ast
import collections
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from common import datasets, util  # noqa: E402


def load_data(data, n, nq, qoff, metric):
    if metric == "l2":
        X, Q, meta = datasets.load_l2(data, n, nq + qoff)
    else:
        X, Q, meta = datasets.load(data, n, nq + qoff)
    X = np.ascontiguousarray(X[:n], dtype=np.float32)
    Q = np.ascontiguousarray(Q[qoff:qoff + nq], dtype=np.float32)
    if len(Q) != nq:
        raise RuntimeError(f"query slice [{qoff}, {qoff + nq}) unavailable ({len(Q)} rows)")
    return X, Q, meta

def union_us(iv):
    iv = sorted(iv)
    tot, cs, ce = 0.0, None, None
    for s, e in iv:
        if cs is None or s > ce:
            if cs is not None:
                tot += ce - cs
            cs, ce = s, e
        else:
            ce = max(ce, e)
    if cs is not None:
        tot += ce - cs
    return tot


def profile_calls(tf, idx, Q, k, ncalls, torch):
    from torch.profiler import profile, ProfilerActivity
    walls = []
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=False) as prof:
        for _ in range(ncalls):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            idx.search(Q, k)
            torch.cuda.synchronize()
            walls.append(time.perf_counter() - t0)
    ev = prof.events()
    kern = collections.defaultdict(lambda: [0, 0.0])
    api = collections.defaultdict(lambda: [0, 0.0])
    iv = []
    for e in ev:
        dt = getattr(e, "device_type", None)
        name = e.name
        if str(dt).endswith("CUDA"):
            dur = e.time_range.end - e.time_range.start
            kern[name][0] += 1
            kern[name][1] += dur
            iv.append((e.time_range.start, e.time_range.end))
        elif name.startswith("cuda") or name.startswith("cu"):
            api[name][0] += 1
            api[name][1] += e.time_range.end - e.time_range.start
    top = sorted(kern.items(), key=lambda kv: -kv[1][1])
    return {"walls_ms": [w * 1e3 for w in walls],
            "gpu_busy_ms_per_call": union_us(iv) / 1e3 / ncalls,
            "gpu_kernel_sum_ms_per_call": sum(v[1] for v in kern.values()) / 1e3 / ncalls,
            "device_events_per_call": sum(v[0] for v in kern.values()) / ncalls,
            "top_kernels": [{"name": n[:160], "count_per_call": v[0] / ncalls, "ms_per_call": v[1] / 1e3 / ncalls}
                            for n, v in top[:40]],
            "host_api": {n: {"count_per_call": v[0] / ncalls, "ms_per_call": v[1] / 1e3 / ncalls}
                         for n, v in sorted(api.items(), key=lambda kv: -kv[1][1])[:25]}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="deep")
    ap.add_argument("--metric", default="ip")
    ap.add_argument("--n", type=int, default=10_000_000)
    ap.add_argument("--nq", type=int, default=512)
    ap.add_argument("--qoff", type=int, default=4096)
    ap.add_argument("--k", type=int, nargs="+", default=[10])
    ap.add_argument("--set", nargs="*", default=[], help="package settings NAME=literal applied after import")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    import faiss
    tf = util.load_anchork()
    for s in a.set:
        name, expr = s.split("=", 1)
        obj = tf
        parts = name.split(".")
        for p_ in parts[:-1]:
            obj = getattr(obj, p_)
        setattr(obj, parts[-1], ast.literal_eval(expr))
    rec = {"provenance": util.provenance(), "args": vars(a), "gpu_start": util.gpu_check(), "cells": []}
    X, Q, meta = load_data(a.data, a.n, a.nq, a.qoff, a.metric)
    rec["data"] = dict(meta, n=len(X), nq=len(Q), d=X.shape[1], qoff=a.qoff)
    d = X.shape[1]
    # FAISS reference (same process, before AnchorK's copies)
    res = faiss.StandardGpuResources()
    cfg = faiss.GpuIndexFlatConfig(); cfg.device = 0; cfg.useFloat16 = False
    fx = (faiss.GpuIndexFlatIP if a.metric == "ip" else faiss.GpuIndexFlatL2)(res, d, cfg)
    fx.add(X)
    ref = {}
    for k in a.k:
        ts = []
        for j in range(5):
            torch.cuda.synchronize(); t0 = time.perf_counter()
            ref[k] = fx.search(Q, k)
            torch.cuda.synchronize(); ts.append(time.perf_counter() - t0)
        rec.setdefault("faiss_ms", {})[k] = [t * 1e3 for t in ts]
    del fx, res
    torch.cuda.empty_cache()
    host = (tf.IndexFlatIP if a.metric == "ip" else tf.IndexFlatL2)(d)
    t0 = time.perf_counter()
    idx = tf.index_cpu_to_all_gpus(host, ngpu=1)
    idx.add(X)
    rec["add_s"] = time.perf_counter() - t0

    def same(D, I, k):
        D0, I0 = ref[k]
        return bool(np.array_equal(D.view(np.uint32), D0.view(np.uint32)) and np.array_equal(I, I0))
    for k in a.k:
        cell = {"k": k}
        t0 = time.perf_counter(); D, I = idx.search(Q, k); cell["first_s"] = time.perf_counter() - t0
        cell["first_same"] = same(D, I, k)
        warm = []
        for j in range(8):
            torch.cuda.synchronize(); t0 = time.perf_counter(); D, I = idx.search(Q, k); torch.cuda.synchronize()
            warm.append({"ms": (time.perf_counter() - t0) * 1e3, "same": same(D, I, k),
                         "path": idx.last_stats.get("path"), "delegated": idx.last_stats.get("delegated_rows")})
        cell["warm"] = warm
        tf.PROFILE = True
        ph = []
        for j in range(3):
            torch.cuda.synchronize(); t0 = time.perf_counter(); D, I = idx.search(Q, k); torch.cuda.synchronize()
            st = {kk: v for kk, v in idx.last_stats.items() if not kk.startswith("_") and kk != "per_gpu"}
            st["wall_ms_outer"] = (time.perf_counter() - t0) * 1e3
            st["same"] = same(D, I, k)
            ph.append(st)
        tf.PROFILE = False
        cell["phases_profiled"] = ph
        pr = profile_calls(tf, idx, Q, k, 2, torch)
        D, I = idx.search(Q, k)
        pr["after_same"] = same(D, I, k)
        cell["torch_profiler"] = pr
        cell["last_stats_unprofiled"] = {kk: v for kk, v in idx.last_stats.items() if not kk.startswith("_")}
        rec["cells"].append(cell)
        print(f"k={k} warm={[round(w['ms'], 2) for w in warm]} busy={pr['gpu_busy_ms_per_call']:.2f} "
              f"walls={[round(x, 2) for x in pr['walls_ms']]} same={pr['after_same']}", flush=True)
        for t in pr["top_kernels"][:12]:
            print(f"   {t['ms_per_call']:8.3f} ms  x{t['count_per_call']:6.1f}  {t['name'][:110]}", flush=True)
        print("   host:", {n: (round(v['count_per_call'], 1), round(v['ms_per_call'], 3))
                           for n, v in list(pr['host_api'].items())[:8]}, flush=True)
    rec["gpu_end"] = util.gpu_check()
    util.jdump(a.out, rec)


if __name__ == "__main__":
    main()

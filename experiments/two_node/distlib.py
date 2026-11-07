"""Data access and FAISS helpers of the distributed runs."""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from common import datasets  # noqa: E402

DS = {"deep": {"query": "query.public.10K.fbin", "metric": "ip"},
      "bigann": {"query": "query.public.10K.u8bin", "metric": "l2"},
      "datacomp": {"query": "query.b32_txt.100K.fbin", "metric": "ip"}}
MMAP = True


def base_for(ds, n):
    """smallest base file of the dataset with at least n rows"""
    rows, path = datasets.base_file(ds, n)
    if rows < n:
        raise FileNotFoundError(f"no base file with >= {n} rows for {ds}")
    return path


def read_rows(path, a, b):
    """rows [a, b) of an .fbin / .u8bin as a float32 array (uint8 converted exactly). float32 files with MMAP: a
    read-only view of the memory-mapped file (no private host copy; pages are file-backed)"""
    dt = np.uint8 if path.endswith(".u8bin") else np.float32
    N, d = (int(x) for x in np.fromfile(path, dtype=np.int32, count=2))
    assert 0 <= a <= b <= N
    mm = np.memmap(path, dtype=dt, mode="r", offset=8, shape=(N, d))
    if MMAP and dt == np.float32:
        return np.asarray(mm[a:b])
    out = np.empty((b - a, d), np.float32)
    step = 1 << 21
    for i in range(a, b, step):
        j = min(b, i + step)
        out[i - a:j - a] = mm[i:j]
    del mm
    return out


def read_queries(ds, nq):
    p = os.path.join(datasets.ddir(ds), DS[ds]["query"])
    dt = np.uint8 if p.endswith(".u8bin") else np.float32
    N, d = (int(x) for x in np.fromfile(p, dtype=np.int32, count=2))
    Q = np.fromfile(p, dtype=dt, offset=8, count=N * d).reshape(N, d)[:nq].astype(np.float32)
    return np.ascontiguousarray(Q)


def tstats(ts):
    a = np.asarray(ts, dtype=np.float64)
    rng = np.random.default_rng(0)
    m = np.median(rng.choice(a, (10000, len(a))), 1)
    return {"median_s": float(np.median(a)), "min_s": float(a.min()), "max_s": float(a.max()),
            "ci95_median_s": [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))],
            "all_s": [float(x) for x in a]}


def same_rows(D, I, Dr, Ir):
    return (D.view(np.int32) == Dr.view(np.int32)).all(1) & (I == Ir).all(1)


def tile_cols_for(d, dev):
    """FAISS 1.8.0 bfKnn tiling (DistanceUtils.cuh chooseTileSize; the same rule as anchork.faiss_tiles):
    query tile rows and index tile columns"""
    rows = 1024 if d <= 32 else 512
    mem = torch.cuda.get_device_properties(dev).total_memory
    target = (512 << 20) if mem <= (4 << 30) else (768 << 20) if mem <= (8 << 30) else (1 << 30)
    return rows, target // (2 * 4) // rows


def load_rows_to(path, a, b, dev, chunk=1 << 22):
    """rows [a, b) of an .fbin / .u8bin into a new fp32 CUDA tensor on dev (uint8 converted exactly)"""
    dt = np.uint8 if path.endswith(".u8bin") else np.float32
    N, d = (int(x) for x in np.fromfile(path, dtype=np.int32, count=2))
    mm = np.memmap(path, dtype=dt, mode="r", offset=8, shape=(N, d))
    X = torch.empty((b - a, d), dtype=torch.float32, device=dev)
    pin = torch.empty((min(chunk, b - a), d), dtype=torch.float32).pin_memory()
    for i in range(a, b, chunk):
        j = min(b, i + chunk)
        pin[:j - i].numpy()[:] = mm[i:j]
        X[i - a:j - a].copy_(pin[:j - i], non_blocking=False)
    del mm
    return X


def bfknn(res, dev, X, Q, k, Dout, Iout, l2):
    """FAISS's own brute-force k-NN (faiss.bfKnn) on device tensors, results written into Dout / Iout"""
    import faiss
    a = faiss.GpuDistanceParams()
    a.metric = faiss.METRIC_L2 if l2 else faiss.METRIC_INNER_PRODUCT
    a.k = k; a.dims = X.shape[1]
    a.vectors = faiss.cast_integer_to_void_ptr(X.data_ptr()); a.vectorsRowMajor = True
    a.vectorType = faiss.DistanceDataType_F32; a.numVectors = X.shape[0]
    a.queries = faiss.cast_integer_to_void_ptr(Q.data_ptr()); a.queriesRowMajor = True
    a.queryType = faiss.DistanceDataType_F32; a.numQueries = Q.shape[0]
    a.outDistances = faiss.cast_integer_to_float_ptr(Dout.data_ptr())
    a.outIndicesType = faiss.IndicesDataType_I64
    a.outIndices = faiss.cast_integer_to_void_ptr(Iout.data_ptr())
    a.device = dev
    faiss.bfKnn(res, a)

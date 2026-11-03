"""Timing, comparison and record helpers shared by the experiments."""
import hashlib
import json
import os
import platform
import subprocess
import sys
import time

import numpy as np

from . import paths  # noqa: F401  (puts the repository root on sys.path)

SETTINGS = ("TIE_ORDER", "TOPK_KERNEL", "AUTO_DISPATCH", "TDTR", "TDTR_ALL", "FUSED_FALLBACK", "PRECISION")


def load_anchork():
    """the library with its hardware probes installed (done by the package at import)"""
    import anchork
    return anchork


def source_hash():
    """sha256 (16 hex) over the library sources (.py, .cu), sorted by relative path"""
    root = os.path.join(paths.REPO, "anchork")
    h = hashlib.sha256()
    for dp, _, fs in sorted(os.walk(root)):
        for f in sorted(fs):
            if f.endswith((".py", ".cu", ".cuh", ".h")):
                p = os.path.join(dp, f)
                h.update(os.path.relpath(p, root).encode()); h.update(open(p, "rb").read())
    return h.hexdigest()[:16]


def provenance(extra=None):
    """software and GPU versions of this run (no host or user information)"""
    p = {"python": sys.version.split()[0], "platform": platform.machine(), "argv": sys.argv,
         "anchork_source_sha256_16": source_hash(), "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
    for m in ("numpy", "torch", "triton", "faiss"):
        try:
            p[m] = __import__(m).__version__
        except Exception as e:  # noqa: BLE001
            p[m] = repr(e)
    try:
        import torch
        p["cuda"] = torch.version.cuda
        p["gpus"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    except Exception:  # noqa: BLE001
        pass
    p.update(extra or {})
    return p


def gpu_check():
    """memory and utilisation of the visible GPUs (to document that they were idle)"""
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.used,utilization.gpu",
                               "--format=csv,noheader"], capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception as e:  # noqa: BLE001
        return repr(e)


def _conv(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, set):
        return sorted(x, key=str)
    return str(x)


def jdump(path, obj):
    """atomic JSON write"""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=_conv)
    os.replace(tmp, path)


def cmp(D, I, D0, I0):
    """row-wise byte comparison of (D, I) with a reference: score bits, ordered ids, id sets"""
    D = np.ascontiguousarray(D, np.float32); I = np.ascontiguousarray(I, np.int64)
    sd = (D.view(np.uint32) == np.ascontiguousarray(D0, np.float32).view(np.uint32)).all(1)
    si = (I == I0).all(1)
    ss = (np.sort(I, 1) == np.sort(I0, 1)).all(1)
    return {"byte_exact": bool((sd & si).all()), "rows_differing": int((~(sd & si)).sum()),
            "score_bit_rows": float(sd.mean()), "ordered_id_rows": float(si.mean()), "id_set_rows": float(ss.mean())}


def same_rows(D, I, Dr, Ir):
    return (D.view(np.int32) == Dr.view(np.int32)).all(1) & (I == Ir).all(1)


def boot_ci(x, B=10000, seed=0):
    """bootstrap 95% interval of the median"""
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    m = np.median(x[rng.integers(0, len(x), (B, len(x)))], axis=1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def ratio_ci(a, b, B=10000, seed=1):
    """median(a) / median(b) and its bootstrap 95% interval"""
    a, b = np.asarray(a), np.asarray(b)
    rng = np.random.default_rng(seed)
    ra = np.median(a[rng.integers(0, len(a), (B, len(a)))], 1)
    rb = np.median(b[rng.integers(0, len(b), (B, len(b)))], 1)
    r = ra / rb
    return float(np.median(a) / np.median(b)), [float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))]


def tstats(ts):
    a = np.asarray(ts, dtype=np.float64)
    q1, q3 = np.percentile(a, [25, 75])
    rng = np.random.default_rng(0)
    m = np.median(rng.choice(a, (10000, len(a))), 1)
    return {"median_s": float(np.median(a)), "iqr_s": float(q3 - q1), "min_s": float(a.min()), "max_s": float(a.max()),
            "cv": float(a.std() / a.mean()) if len(a) > 1 else 0.0,
            "ci95_median_s": [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))], "all_s": [float(x) for x in a]}


def sha(a, chunk=1 << 20):
    """streaming sha256 of an array's bytes"""
    h = hashlib.sha256()
    flat = a.reshape(-1)
    for i in range(0, flat.size, chunk):
        h.update(np.ascontiguousarray(flat[i:i + chunk]).tobytes())
    return h.hexdigest()


def faiss_gpu_index(metric, d, X, device=0, fp16=False):
    """FAISS 1.8.0 GpuIndexFlat{IP,L2}, fp32 storage (the reference), one GPU; returns (index, resources)"""
    import faiss
    res = faiss.StandardGpuResources(); cfg = faiss.GpuIndexFlatConfig(); cfg.device = device; cfg.useFloat16 = fp16
    idx = (faiss.GpuIndexFlatIP if metric == "ip" else faiss.GpuIndexFlatL2)(res, d, cfg)
    idx.add(X)
    return idx, res

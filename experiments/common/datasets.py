"""Dataset access. Files are read as plain arrays (never executed).

Layout under ANCHORK_DATA (see REPRODUCE.md for sources):
  deep1b/    base.<N>.fbin (the 1B base or any prefix crop), query.public.10K.fbin
  bigann/    base.<N>.u8bin, query.public.10K.u8bin
  t2i/       base.<N>.fbin, query.public.100K.fbin
  laion/     img_emb/img_emb_{0..49}.npy, text_emb/text_emb_{0..1}.npy   (float16, CLIP ViT-B/32)
  datacomp/  base.b32_img.fbin, query.b32_txt.100K.fbin                 (built by data/prepare_datacomp.py)
  food101/   derived/base.dinov2b.fbin, derived/ids.tsv                  (built by experiments/food101/embed.py)
A base file with N rows is any prefix of the published base; the loader takes the smallest file holding n rows.
Synthetic data: name "synth:<spec>" (synth.py).

load(name, n, nq)     inner-product experiments: X (n x d), Q (nq x d) float32. BIGANN rows are L2-normalised here
                      (IP = cosine); query files shorter than nq are extended with base rows after the slice.
load_l2(name, n, nq)  squared-L2 experiments: raw values; a query file shorter than nq is repeated.
"""
import glob
import os
import re

import numpy as np

from . import paths
from . import synth

ALIASES = {"deep": "deep1b", "deep1b": "deep1b", "bigann": "bigann", "t2i": "t2i", "laion": "laion",
           "datacomp": "datacomp", "food101": "food101"}
QUERY = {"deep1b": "query.public.10K.fbin", "bigann": "query.public.10K.u8bin", "t2i": "query.public.100K.fbin",
         "datacomp": "query.b32_txt.100K.fbin"}


def ddir(name):
    return os.path.join(paths.DATA, ALIASES.get(name, name))


def read_bin(path, n=None, offset_rows=0):
    """.fbin / .u8bin / .i8bin (int32 n, int32 d, rows) or .npy, as float32"""
    if path.endswith(".npy"):
        a = np.load(path, mmap_mode="r")
        n = len(a) - offset_rows if n is None else n
        return np.ascontiguousarray(a[offset_rows:offset_rows + n], dtype=np.float32)
    dt = np.uint8 if path.endswith(".u8bin") else np.int8 if path.endswith(".i8bin") else np.float32
    hdr = np.fromfile(path, dtype=np.int32, count=2)
    N, d = int(hdr[0]), int(hdr[1])
    n = N - offset_rows if n is None else min(n, N - offset_rows)
    mm = np.memmap(path, dtype=dt, mode="r", offset=8 + offset_rows * d * np.dtype(dt).itemsize, shape=(n, d))
    out = np.empty((n, d), np.float32)
    step = 1 << 20
    for a in range(0, n, step):
        out[a:a + step] = mm[a:a + step]
    return out


def base_file(name, n):
    """smallest base file of the dataset with at least n rows"""
    d = ddir(name)
    fs = [f for f in glob.glob(os.path.join(d, "base*.fbin")) + glob.glob(os.path.join(d, "base*.u8bin"))]
    if not fs:
        raise FileNotFoundError(f"no base file under {d} (see REPRODUCE.md)")
    crops = sorted((int(np.fromfile(f, dtype=np.int32, count=1)[0]), f) for f in fs)
    return next(((c, f) for c, f in crops if c >= n), crops[-1])


def _npy_chunks(pattern, n, offset=0):
    """rows [offset, offset + n) of numbered .npy chunks (pattern with {a..b}), as float32"""
    m = re.search(r"\{(\d+)\.\.(\d+)\}", pattern)
    files = [pattern[:m.start()] + str(i) + pattern[m.end():] for i in range(int(m.group(1)), int(m.group(2)) + 1)]
    out, got, skip = [], 0, offset
    for f in files:
        if got >= n:
            break
        a = np.load(f, mmap_mode="r")
        if skip >= len(a):
            skip -= len(a)
            continue
        take = min(len(a) - skip, n - got)
        out.append(np.asarray(a[skip:skip + take], dtype=np.float32)); got += take; skip = 0
    return np.ascontiguousarray(np.concatenate(out))


def _normalise(a):
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    return a


def load(name, n, nq, qsource="dataset"):
    """X (n x d), Q (nq x d), meta. qsource="self": the queries are the first nq index rows."""
    if qsource == "self":
        X, _, meta = load(name, n, 1)
        meta = dict(meta, query=f"index rows [0, {nq}) (self-join)", nq=min(nq, len(X)))
        return X, np.ascontiguousarray(X[:nq]), meta
    if name.startswith("synth:"):
        spec = name[6:]
        X = synth.index(spec, n)
        Q = synth.queries(spec, nq, X)
        return X, Q, {"dataset": name, "kind": "synthetic", "spec": spec, "n": n, "nq": nq}
    key = ALIASES.get(name, name)
    if key == "laion":                                           # fp16 .npy chunks, text queries
        d = ddir(name)
        X = _npy_chunks(os.path.join(d, "img_emb", "img_emb_{0..49}.npy"), n)
        Q = _npy_chunks(os.path.join(d, "text_emb", "text_emb_{0..1}.npy"), nq)
        return X, Q, {"dataset": "laion", "n": len(X), "d": X.shape[1], "query": "text embeddings (first rows)",
                      "source_dtype": "float16", "nq": len(Q)}
    if key == "food101":
        X = read_bin(os.path.join(ddir(name), "derived", "base.dinov2b.fbin"), n)
        return X, np.ascontiguousarray(X[:nq]), {"dataset": "food101", "n": len(X), "d": X.shape[1],
                                                "query": "index rows (self-join)"}
    rows, base = base_file(name, n)
    X = read_bin(base, n)
    if key == "bigann":                                          # uint8 SIFT: L2-normalise so IP = cosine
        X = _normalise(X)
    meta = {"dataset": key, "n": len(X), "d": X.shape[1], "base": os.path.basename(base)}
    qf = os.path.join(ddir(name), QUERY[key]) if key in QUERY else None
    if qsource == "dataset" and qf and os.path.exists(qf):
        Q = read_bin(qf)
        if len(Q) < nq:                                          # extend with held-out base rows beyond the slice
            if rows < len(X) + nq - len(Q):
                rows, base = base_file(name, len(X) + nq - len(Q))
            extra = read_bin(base, nq - len(Q), offset_rows=len(X))
            Q = np.concatenate([Q, extra])
            meta["query_extended_from_base_rows"] = [len(X), len(X) + len(extra)]
        Q = Q[:nq]
        meta["query"] = os.path.basename(qf)
    else:                                                        # held-out base rows
        Q = read_bin(base, nq, offset_rows=len(X))
        meta["query"] = f"base rows [{len(X)}, {len(X) + nq})"
    if key == "bigann":
        Q = _normalise(Q)
        meta["note"] = "rows L2-normalised (IP = cosine)"
    meta["nq"] = len(Q)
    return np.ascontiguousarray(X), np.ascontiguousarray(Q), meta


def load_l2(name, n, nq, repeat=True):
    """squared-L2 experiments: raw (not normalised) base rows and the official queries (repeated to nq if needed)"""
    key = ALIASES.get(name, name)
    _, base = base_file(name, n)
    X = read_bin(base, n)
    Q = read_bin(os.path.join(ddir(name), QUERY[key]))
    meta = {"dataset": key, "n": len(X), "d": X.shape[1], "base": os.path.basename(base), "query": QUERY[key],
            "queries_in_file": len(Q), "values": "raw (not normalised)"}
    if repeat and len(Q) < nq:
        reps = -(-nq // len(Q))
        Q = np.tile(Q, (reps, 1))
        meta["query_note"] = f"the {len(Q) // reps} official queries repeated {reps}x"
    Q = np.ascontiguousarray(Q[:nq]) if repeat else np.ascontiguousarray(Q)
    meta["nq"] = len(Q)
    return np.ascontiguousarray(X), Q, meta


def load_scaling(dataset, n, nq):
    """scaling experiments: as load(); DataComp beyond its 100,000 text queries repeats the query set"""
    if ALIASES.get(dataset, dataset) == "datacomp" and nq > 100_000:
        X, Q, meta = load(dataset, n, 100_000)
        reps = -(-nq // len(Q))
        Q = np.ascontiguousarray(np.tile(Q, (reps, 1))[:nq])
        return X, Q, dict(meta, query=f"{meta.get('query')} repeated x{reps} (first {nq} rows)", query_repeated=reps)
    X, Q, meta = load(dataset, n, nq)
    assert len(Q) == nq, (len(Q), nq)
    return X, Q, meta

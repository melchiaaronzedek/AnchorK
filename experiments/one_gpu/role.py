"""One method ("role") in a fresh process, every K of one cell (dataset, N, nq, query offset).

  python role.py --role R --data deep --metric ip --n 10000000 --nq 512 --qoff 4096 --ks 1 10 100 1000 \
      --run DIR --refdir SCRATCH_DIR

Roles:
  faiss          FAISS 1.8.0 GpuIndexFlat{IP,L2}, fp32 storage (the reference; writes REFDIR/ref_k<K>.npz from its
                 first timed call)
  oracle         exact canonical oracle (common/oracle.py; writes REFDIR/canon_k<K>.npz); not timed
  anchork        AnchorK, TIE_ORDER = "faiss" (byte-identical to FAISS 1.8.0)
  anchork_canon  AnchorK, TIE_ORDER = "canonical" (RN32 score, identifier tie-break)
  anchork_s1     AnchorK with the unfused cuBLAS scan, no CUDA-graph pass 1, per-tile TDTR bookkeeping
  anchork_s2     AnchorK with the fused scan, no CUDA-graph pass 1, per-tile TDTR bookkeeping
                 (s1, s2 and anchork are the three stages of the kernel ladder figure; every stage is exact)
Protocol: build (untimed; AnchorK roles: the first call is untimed as well: lazy copies, probes, compilation), 8
warm-up calls, 7 timed calls (torch.cuda.synchronize around each; host numpy in, host numpy out). Every timed call of
a reference-byte role is compared byte for byte (D bits, I) with the FAISS reference of the same cell; every timed
call of the canonical role with the oracle. Writes DIR/<role>.json. Run faiss (and oracle) first.
"""
import argparse
import hashlib
import os
import sys
import time
import traceback

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from common import datasets, util  # noqa: E402

REF_ROLES = ("anchork", "anchork_s1", "anchork_s2")
CANON_ROLES = ("anchork_canon",)
STAGES = {"anchork_s1": {"TOPK_KERNEL": "torch", "GRAPH_REF": False, "tdtr.VEC_FLAGS": False},
          "anchork_s2": {"GRAPH_REF": False, "tdtr.VEC_FLAGS": False},
          "anchork": {}, "anchork_canon": {"TIE_ORDER": "canonical"}}


def load_data(data, metric, n, nq, qoff):
    if metric == "l2":
        X, Q, meta = datasets.load_l2(data, n, nq + qoff)
    else:
        X, Q, meta = datasets.load(data, n, nq + qoff)
    if "query_note" in meta:
        raise RuntimeError(f"not enough distinct queries: {meta['query_note']}")
    X = np.ascontiguousarray(X[:n], dtype=np.float32)
    Q = np.ascontiguousarray(Q[qoff:qoff + nq], dtype=np.float32)
    if len(Q) != nq or len(X) != n:
        raise RuntimeError("slice unavailable")
    meta["Q_sha256"] = hashlib.sha256(Q.tobytes()).hexdigest()
    h = hashlib.sha256()
    for a in range(0, len(X), max(1, len(X) // 64)):
        h.update(X[a].tobytes())
    meta["X_rowsample_sha256"] = h.hexdigest()
    meta["X_shape"] = list(X.shape)
    return X, Q, meta


def apply_settings(ak, settings):
    for k, v in settings.items():
        mod, name = (ak._tdtr, k.split(".", 1)[1]) if k.startswith("tdtr.") else (ak, k)
        setattr(mod, name, v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", required=True, choices=("faiss", "oracle") + tuple(STAGES))
    ap.add_argument("--data", required=True)
    ap.add_argument("--metric", default="ip", choices=("ip", "l2"))
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--nq", type=int, required=True)
    ap.add_argument("--qoff", type=int, default=0)
    ap.add_argument("--ks", type=int, nargs="+", default=[1, 10, 100, 1000])
    ap.add_argument("--run", required=True, help="output directory of this cell")
    ap.add_argument("--refdir", required=True, help="where the reference / oracle arrays live (scratch)")
    ap.add_argument("--warm", type=int, default=8)
    ap.add_argument("--reps", type=int, default=7)
    a = ap.parse_args()
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    os.makedirs(a.run, exist_ok=True); os.makedirs(a.refdir, exist_ok=True)
    out = os.path.join(a.run, f"{a.role}.json")
    rec = {"role": a.role, "args": vars(a), "status": "error", "cells": {},
           "provenance": util.provenance({"role": a.role}), "gpu_start": util.gpu_check()}
    t_all = time.perf_counter()
    try:
        X, Q, meta = load_data(a.data, a.metric, a.n, a.nq, a.qoff)
        rec["data"] = meta
        d = X.shape[1]
        if a.role == "oracle":
            from common import oracle as O
            kmax = max(a.ks)
            t0 = time.perf_counter()
            Ds, Is = [], []
            if a.metric == "ip":
                for b in range(0, len(Q), 512):
                    Db, Ib = O.oracle_ip(X, Q[b:b + 512], kmax)
                    Ds.append(Db); Is.append(Ib)
            else:
                if not bool((X == np.round(X)).all() and (Q == np.round(Q)).all()):
                    raise RuntimeError("L2 oracle: integer data required here")
                for b in range(0, len(Q), 1024):
                    Db, Ib = O.oracle_l2_int(X, Q[b:b + 1024], kmax)
                    Ds.append(Db); Is.append(Ib)
            D0, I0 = np.concatenate(Ds), np.concatenate(Is)
            rec["oracle_s"] = time.perf_counter() - t0
            for k in a.ks:
                np.savez(os.path.join(a.refdir, f"canon_k{k}.npz"), D=D0[:, :k], I=I0[:, :k])
            rec["status"] = "ok"
            return
        torch.cuda.synchronize(); t0 = time.perf_counter()
        if a.role == "faiss":
            idx, _res = util.faiss_gpu_index(a.metric, d, X)
            stats = lambda: None  # noqa: E731
        else:
            ak = util.load_anchork()
            apply_settings(ak, STAGES[a.role])
            rec["settings"] = {k: getattr(ak, k, None) for k in util.SETTINGS + ("GRAPH_REF",)}
            rec["settings"]["tdtr.VEC_FLAGS"] = ak._tdtr.VEC_FLAGS
            host = (ak.IndexFlatIP if a.metric == "ip" else ak.IndexFlatL2)(d)
            idx = ak.index_cpu_to_all_gpus(host, ngpu=1); idx.add(X)
            stats = lambda: {kk: v for kk, v in (idx.last_stats or {}).items() if not kk.startswith("_")}  # noqa: E731
        search = lambda k: idx.search(Q, k)  # noqa: E731
        torch.cuda.synchronize(); rec["build_s"] = time.perf_counter() - t0
        for k in a.ks:
            cell = {"k": k, "warm_ms": [], "times_ms": [], "checks": [], "stats": []}
            try:
                if a.role != "faiss":
                    t0 = time.perf_counter(); search(k); cell["first_call_s"] = time.perf_counter() - t0
                ref = canon = None
                rp = os.path.join(a.refdir, f"ref_k{k}.npz"); cp = os.path.join(a.refdir, f"canon_k{k}.npz")
                if a.role != "faiss" and os.path.exists(rp):
                    z = np.load(rp); ref = (z["D"], z["I"])
                if os.path.exists(cp):
                    z = np.load(cp); canon = (z["D"], z["I"])
                first = None
                for ph, cnt in (("warm", a.warm), ("time", a.reps)):
                    for _ in range(cnt):
                        torch.cuda.synchronize(); t0 = time.perf_counter()
                        D, I = search(k)
                        torch.cuda.synchronize(); dt = time.perf_counter() - t0
                        if ph == "warm":
                            cell["warm_ms"].append(dt * 1e3)
                            continue
                        D = np.ascontiguousarray(D, np.float32); I = np.ascontiguousarray(I, np.int64)
                        cell["times_ms"].append(dt * 1e3)
                        chk = {}
                        if first is None:
                            first = (D.copy(), I.copy())
                            if a.role == "faiss":
                                np.savez(rp, D=D, I=I)
                        chk["self"] = util.cmp(D, I, *first)["byte_exact"]
                        if ref is not None:
                            chk["vs_faiss"] = util.cmp(D, I, *ref)
                        if canon is not None:
                            chk["vs_canon"] = util.cmp(D, I, *canon)
                        cell["checks"].append(chk)
                        s = stats()
                        if s is not None:
                            cell["stats"].append({kk: v for kk, v in s.items() if kk in (
                                "path", "delegated_rows", "tie_rows", "candidates", "escalated", "brute_rows",
                                "nonexact_rows", "contract_met", "rows_by_path", "faiss_rows_by_reason", "wall_s",
                                "tdtr_all_answered_rows", "tdtr_answered_rows", "fused_overflow_rows")})
                t = np.array(cell["times_ms"])
                cell["median_ms"] = float(np.median(t)); cell["ci95_ms"] = util.boot_ci(t)
                cell["min_ms"] = float(t.min()); cell["max_ms"] = float(t.max())
                if a.role in REF_ROLES:
                    cell["contract"] = "reference-byte (FAISS 1.8.0 D bits, I, order)"
                    cell["contract_ok"] = bool(ref is not None and all(c["vs_faiss"]["byte_exact"] for c in cell["checks"]))
                elif a.role in CANON_ROLES:
                    cell["contract"] = "canonical (RN32 score, id tie-break)"
                    cell["contract_ok"] = bool(canon is not None and all(c["vs_canon"]["byte_exact"] for c in cell["checks"]))
                else:
                    cell["contract"] = "reference"; cell["contract_ok"] = all(c["self"] for c in cell["checks"])
                cell["status"] = "ok"
            except Exception:  # noqa: BLE001
                cell["status"] = "error"; cell["error"] = traceback.format_exc()[-3000:]
            rec["cells"][str(k)] = cell
            print(f"{a.role} k={k}: {cell.get('median_ms', float('nan')):.2f} ms {cell.get('status')} "
                  f"contract_ok={cell.get('contract_ok')}", flush=True)
            torch.cuda.empty_cache()
        rec["status"] = "ok"
    except Exception:  # noqa: BLE001
        rec["error"] = traceback.format_exc()
        print(rec["error"], flush=True)
    finally:
        rec["wall_s"] = time.perf_counter() - t_all
        util.jdump(out, rec)


if __name__ == "__main__":
    main()

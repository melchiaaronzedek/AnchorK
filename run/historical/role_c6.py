"""certex_r6 (15 Dec 2026): copy of anchork_v2_ties/role_v2.py. Roles v2ref (FAISS tie order) and v2canon (canonical
(RN32 score, id) order) load the final engine through anchork_v2/r4/stale/r4_load.py (engine_r5, hash-checked).
Previous docstring: anchork_v2_ties copy of code/experimental/v9rc/role_v9.py (unchanged protocol) with role v2ref = this directory's
engine (twinflat_v2, TIE_ORDER = "faiss") and optional per-role settings (--set KEY=VAL ...). Original docstring:

v9rc benchmark: one method ("role") in a fresh process, every K of one cell (dataset, N, nq, query offset).

  python role_v9.py --role R --data deep --metric ip --n 10000000 --nq 512 --qoff 4096 --ks 1 10 100 1000 --run DIR

Roles and their contracts:
  faiss         FAISS 1.8.0 GpuIndexFlat{IP,L2}, fp32 (the reference; writes DIR/ref_k<K>.npz from its first timed call)
  oracle        canonical exact oracle (oracle_v9.py; writes DIR/canon_k<K>.npz); not timed
  frozen        frozen release c0bdaf4ec2cef01d (reference-byte contract)
  v8            v8rc b81976feb14888bd + its add-on (reference-byte contract)
  v9ref         v9rc, TIE_ORDER = "faiss" (reference-byte contract)
  v9canon       v9rc, TIE_ORDER = "canonical" (RN32 score + identifier tie-break)
  certex        native CertEx 0.1.0 (its own contract; checked against both references, failures allowed)
  certex_canon  native CertEx top-K' + canonical adapter (RN32 score + id; boundary separation, doubling K' to 2048,
                then the exhaustive oracle for the remaining rows; everything inside the timed call)
Protocol: build (untimed; TwinFlat roles: first call untimed as well, as in every earlier TwinFlat benchmark: lazy copies
and calibration), 8 warm-up calls, 7 timed calls (torch.cuda.synchronize before/after; host numpy in, host numpy out).
Every timed call of a reference-byte role is compared byte for byte (D bits, I) with the FAISS reference of the same
cell; every timed call of a canonical role with the oracle. A reference-byte role whose output differs is a hard error
recorded in its JSON. Writes DIR/<role>.json.
"""
import argparse
import hashlib
import json
import os
import sys
import time
import traceback

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
A2 = os.path.join(os.environ["ANCHORK_WORKSPACE"], "code", "experimental", "anchork_v2")
ROOT = os.environ["ANCHORK_WORKSPACE"]
for p in (f"{ROOT}/code/bench", f"{ROOT}/code", f"{ROOT}/code/experimental/v9rc", A2, A2 + "/r4/stale"):
    if p not in sys.path:
        sys.path.insert(0, p)
import r4_load  # noqa: E402
r4_load.early()

REF_ROLES = ("frozen", "v8", "v9ref", "v2ref")
CANON_ROLES = ("v9canon", "v2canon", "certex_canon")


def load_data(data, metric, n, nq, qoff):
    if metric == "l2":
        import l2_bench
        X, Q, meta = l2_bench.load(data, n, nq + qoff)
    else:
        import data as dm
        X, Q, meta = dm.load(data, n, nq + qoff)
    if "query_note" in meta:
        raise RuntimeError(f"not enough distinct queries: {meta['query_note']}")
    X = np.ascontiguousarray(X[:n], dtype=np.float32)
    Q = np.ascontiguousarray(Q[qoff:qoff + nq], dtype=np.float32)
    if len(Q) != nq or len(X) != n:
        raise RuntimeError("slice unavailable")
    meta = {k: v for k, v in meta.items() if k not in ("ready",)}
    meta["Q_sha256"] = hashlib.sha256(Q.tobytes()).hexdigest()
    h = hashlib.sha256()
    for a in range(0, len(X), max(1, len(X) // 64)):
        h.update(X[a].tobytes())
    meta["X_rowsample_sha256"] = h.hexdigest()
    meta["X_shape"] = list(X.shape)
    return X, Q, meta


def cmp(D, I, D0, I0):
    D = np.ascontiguousarray(D, np.float32); I = np.ascontiguousarray(I, np.int64)
    sd = (D.view(np.uint32) == np.ascontiguousarray(D0, np.float32).view(np.uint32)).all(1)
    si = (I == I0).all(1)
    ss = (np.sort(I, 1) == np.sort(I0, 1)).all(1)
    return {"byte_exact": bool((sd & si).all()), "rows_differing": int((~(sd & si)).sum()),
            "score_bit_rows": float(sd.mean()), "ordered_id_rows": float(si.mean()), "id_set_rows": float(ss.mean())}


def boot_ci(x, B=10000, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    m = np.median(x[rng.integers(0, len(x), (B, len(x)))], axis=1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


# ── CertEx canonical adapter (RN32 + id) ─────────────────────────────────────────────────────────────────────────
class CertExCanon:
    """native CertEx exact top-K' -> canonical (RN32 score, id) answer. IP: exact RN32 values of the K' returned ids
    (fp64 direct sums with a rigorous interval, exact Fractions where the interval holds an fp32 boundary); integer L2:
    CertEx's own exact integer distances. A row is final when its K-th canonical value is strictly better than the
    K'-th (then no unreturned column can reach the K-th canonical value, given native exactness); else K' doubles up to
    2048, then the exhaustive oracle answers the row. Premise: CertEx's returned K' are exact top-K' (its claim)."""

    def __init__(self, idx, X, metric, k, Xdev):
        self.idx, self.X, self.metric, self.k, self.Xdev = idx, X, metric, k, Xdev
        import torch
        self.torch = torch
        self.xn = Xdev.double().norm(dim=1) * (1 + 2.0 ** -20)
        self.last_stats = {}

    def _values(self, q, I):
        import oracle_v9 as O
        torch = self.torch
        d = q.shape[1]
        x = self.Xdev[I]                                         # (B, K', d)
        if self.metric == "l2":                                  # integer data: exact
            return ((q[:, None, :].double() - x.double()) ** 2).sum(2).float()
        s = (q[:, None, :].double() * x.double()).sum(2)
        u = 2.0 ** -53
        e = 2 * (d * u / (1 - d * u)) * (q.double().norm(dim=1) * (1 + 2.0 ** -20))[:, None] * self.xn[I]
        lo = torch.nextafter(s - e, torch.full_like(s, -float("inf"))).float() + 0.0
        hi = torch.nextafter(s + e, torch.full_like(s, float("inf"))).float() + 0.0
        amb = torch.nonzero(lo != hi)
        if len(amb):
            qa = q.cpu().numpy(); Ia = I.cpu().numpy()
            for r, j in amb.cpu().numpy():
                lo[r, j] = float(O._rn32_frac(O._exact_ip(qa[r], self.X[Ia[r, j]])))
            self.last_stats["exact_pairs"] = self.last_stats.get("exact_pairs", 0) + len(amb)
        return lo

    def search(self, Q):
        torch = self.torch
        import oracle_v9 as O
        k, n = self.k, len(self.X)
        q = torch.as_tensor(Q, device="cuda")
        B = len(Q)
        Dout = torch.empty((B, k), dtype=torch.float32, device="cuda")
        Iout = torch.empty((B, k), dtype=torch.int64, device="cuda")
        active = torch.arange(B, device="cuda")
        kp = min(n, 2048, k + 32)
        rounds = []
        self.last_stats = {}
        while True:
            qa = q[active]
            _, I = self.idx.search(qa, k=kp, batch=2048, anchors=128, probe_lists=2)
            I = I.long()
            V = self._values(qa, I)
            key_v = V if self.metric == "l2" else -V
            o = torch.argsort(I, dim=1, stable=True)
            V, I, key_v = V.gather(1, o), I.gather(1, o), key_v.gather(1, o)
            o = torch.argsort(key_v, dim=1, stable=True)
            V, I = V.gather(1, o), I.gather(1, o)
            if kp < n:
                sep = (V[:, k - 1] < V[:, -1]) if self.metric == "l2" else (V[:, k - 1] > V[:, -1])
            else:
                sep = torch.ones(len(active), dtype=torch.bool, device="cuda")
            Dout[active[sep]] = V[sep, :k]; Iout[active[sep]] = I[sep, :k]
            rounds.append((int(len(active)), kp))
            active = active[~sep]
            if not len(active) or kp >= min(n, 2048):
                break
            kp = min(n, 2048, kp * 2)
        D, I = Dout.cpu().numpy(), Iout.cpu().numpy()
        if len(active):
            rows = active.cpu().numpy()
            if self.metric == "ip":
                Dx, Ix = O.oracle_ip(self.X, Q[rows], k)
            else:
                Dx, Ix = O.oracle_l2_int(self.X, Q[rows], k)
            D[rows], I[rows] = Dx, Ix
        self.last_stats.update(rounds=rounds, exhaustive_rows=int(len(active)))
        return D, I


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--metric", default="ip")
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--nq", type=int, required=True)
    ap.add_argument("--qoff", type=int, default=0)
    ap.add_argument("--ks", type=int, nargs="+", default=[1, 10, 100, 1000])
    ap.add_argument("--run", required=True)
    ap.add_argument("--refdir", required=True, help="where the reference / oracle arrays live (scratch)")
    ap.add_argument("--warm", type=int, default=8)
    ap.add_argument("--reps", type=int, default=7)
    ap.add_argument("--set", nargs="*", default=[], help="engine settings KEY=VAL (v2ref / v9ref)")
    a = ap.parse_args()
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    os.makedirs(a.run, exist_ok=True); os.makedirs(a.refdir, exist_ok=True)
    out = os.path.join(a.run, f"{a.role}.json")
    rec = {"role": a.role, "args": vars(a), "status": "error", "cells": {}, "python": sys.executable,
           "torch": torch.__version__, "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0)}
    t_all = time.perf_counter()
    try:
        if not a.role.startswith("certex"):
            import faiss
            rec["faiss"] = faiss.__version__
        if a.role in ("frozen", "v8", "v9ref", "v9canon", "faiss", "oracle", "v2ref", "v2canon"):
            import v9_common as C
            import v2_common as C2
            rec["provenance"] = C2.provenance({"role": a.role})
            rec["gpu_start"] = C.gpu_check()
        X, Q, meta = load_data(a.data, a.metric, a.n, a.nq, a.qoff)
        rec["data"] = meta
        d = X.shape[1]
        if a.role == "oracle":
            import oracle_v9 as O
            kmax = max(a.ks)
            t0 = time.perf_counter()
            if a.metric == "ip":
                Ds, Is = [], []
                for b in range(0, len(Q), 512):
                    Db, Ib = O.oracle_ip(X, Q[b:b + 512], kmax)
                    Ds.append(Db); Is.append(Ib)
                D0, I0 = np.concatenate(Ds), np.concatenate(Is)
            else:
                ints = bool((X == np.round(X)).all() and (Q == np.round(Q)).all())
                if not ints:
                    raise RuntimeError("L2 oracle: integer data required here")
                Ds, Is = [], []
                for b in range(0, len(Q), 1024):
                    Db, Ib = O.oracle_l2_int(X, Q[b:b + 1024], kmax)
                    Ds.append(Db); Is.append(Ib)
                D0, I0 = np.concatenate(Ds), np.concatenate(Is)
            rec["oracle_s"] = time.perf_counter() - t0
            for k in a.ks:
                np.savez(os.path.join(a.refdir, f"canon_k{k}.npz"), D=D0[:, :k], I=I0[:, :k])
            rec["status"] = "ok"
            return
        # ---- build ----
        torch.cuda.synchronize(); t0 = time.perf_counter()
        if a.role == "faiss":
            res = faiss.StandardGpuResources(); cfg = faiss.GpuIndexFlatConfig(); cfg.device = 0; cfg.useFloat16 = False
            idx = (faiss.GpuIndexFlatIP if a.metric == "ip" else faiss.GpuIndexFlatL2)(res, d, cfg); idx.add(X)
            search = lambda k: idx.search(Q, k)  # noqa: E731
            stats = lambda: None  # noqa: E731
        elif a.role in ("frozen", "v8", "v9ref", "v9canon", "v2ref", "v2canon"):
            import v9_common as C
            import v2_common as C2
            if a.role in ("v2ref", "v2canon"):
                tf, rec["engine_info"] = r4_load.load()
            else:
                tf = C.load("v9" if a.role.startswith("v9") else a.role)
            for kv in a.set:
                kk, vv = kv.split("=", 1); cur = getattr(tf, kk)
                setattr(tf, kk, vv if isinstance(cur, str) or cur is None else type(cur)(vv) if not isinstance(cur, bool) else vv in ("1", "True", "true"))
            rec["set"] = a.set
            if a.role in ("v9canon", "v2canon"):
                tf.TIE_ORDER = "canonical"
            rec["settings"] = {k: getattr(tf, k, None) for k in ("TIE_ORDER", "TOPK_KERNEL", "AUTO_DISPATCH", "TDTR",
                                                                 "TDTR_ALL", "FUSED_FALLBACK", "PRECISION", "IL2",
                                                                 "IL2_ALL", "FREE_CACHE")}
            rec["module_file"] = tf.__file__
            host = (tf.IndexFlatIP if a.metric == "ip" else tf.IndexFlatL2)(d)
            idx = tf.index_cpu_to_all_gpus(host, ngpu=1); idx.add(X)
            search = lambda k: idx.search(Q, k)  # noqa: E731
            stats = lambda: {kk: v for kk, v in (idx.last_stats or {}).items() if not kk.startswith("_")}  # noqa: E731
        elif a.role in ("certex", "certex_canon"):
            import certex
            import importlib.metadata as md
            rec["certex"] = md.version("certex")
            rec["certex_wheel_sha256"] = "c0a0ca1cb284f2a9de942b19c6a783b767ffdd03dc5477d2a181f095fdac05f2 (recorded by the Codex setup; not re-verified)"
            ints = a.metric == "l2" and bool((X == np.round(X)).all() and X.min() >= 0 and X.max() <= 255)
            store = X.astype(np.uint8) if (a.role == "certex_canon" and ints) else X
            rec["certex_storage_dtype"] = str(store.dtype)
            rec["certex_settings"] = dict(metric=a.metric, width="auto", storage="device", anchor_stride=16, n_lists=0,
                                          batch=2048, anchors=128, probe_lists=2)
            idx = certex.Index(d, metric=a.metric, width="auto", storage="device", anchor_stride=16, n_lists=0)
            idx.add(store)
            if a.role == "certex":
                Qn = Q.astype(store.dtype) if store.dtype != np.float32 else Q
                search = lambda k: idx.search(Qn, k=k, batch=2048, anchors=128, probe_lists=2)  # noqa: E731
                stats = lambda: None  # noqa: E731
            else:
                Xdev = torch.as_tensor(X, device="cuda")
                adapters = {}

                def search(k):
                    if k not in adapters:
                        adapters[k] = CertExCanon(idx, X, a.metric, k, Xdev)
                    Qn = Q.astype(store.dtype) if store.dtype != np.float32 else Q
                    if store.dtype != np.float32:     # integer queries for the uint8 index (exact values)
                        adp = adapters[k]
                        D, I = adp.search(Qn)
                        return D, I
                    return adapters[k].search(Q)
                stats = lambda: None  # noqa: E731
        else:
            raise ValueError(a.role)
        torch.cuda.synchronize(); rec["build_s"] = time.perf_counter() - t0
        for k in a.ks:
            cell = {"k": k, "warm_ms": [], "times_ms": [], "checks": [], "stats": []}
            try:
                if a.role in ("frozen", "v8", "v9ref", "v9canon", "v2ref", "v2canon"):
                    t0 = time.perf_counter(); search(k); cell["first_call_s"] = time.perf_counter() - t0
                ref = canon = None
                rp = os.path.join(a.refdir, f"ref_k{k}.npz"); cp = os.path.join(a.refdir, f"canon_k{k}.npz")
                if a.role != "faiss" and os.path.exists(rp):
                    z = np.load(rp); ref = (z["D"], z["I"])
                if os.path.exists(cp):
                    z = np.load(cp); canon = (z["D"], z["I"])
                first = None
                for ph, cnt in (("warm", a.warm), ("time", a.reps)):
                    for j in range(cnt):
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
                        chk["self"] = cmp(D, I, *first)["byte_exact"]
                        if ref is not None:
                            chk["vs_faiss"] = cmp(D, I, *ref)
                        if canon is not None:
                            chk["vs_canon"] = cmp(D, I, *canon)
                        cell["checks"].append(chk)
                        s = stats()
                        if s is not None:
                            cell["stats"].append({kk: v for kk, v in s.items() if kk in (
                                "path", "delegated_rows", "tie_rows", "candidates", "escalated", "brute_rows",
                                "nonexact_rows", "contract_met", "rows_by_path", "faiss_rows_by_reason", "wall_s",
                                "tdtr_all_answered_rows", "tdtr_answered_rows", "fused_overflow_rows", "il2_rows",
                                "il2_flag_pairs", "il2_flag_rows", "il2_mismatch_rows", "il2_left_rows", "il2_tie_rows",
                                "il2_all_rows", "il2_oom_retries", "il2_probe_rows", "il2_probe_bad_rows")})
                t = np.array(cell["times_ms"])
                cell["median_ms"] = float(np.median(t)); cell["ci95_ms"] = boot_ci(t)
                cell["min_ms"] = float(t.min()); cell["max_ms"] = float(t.max())
                if a.role in REF_ROLES:
                    cell["contract"] = "reference-byte (FAISS 1.8.0 D bits, I, order)"
                    cell["contract_ok"] = bool(ref is not None and all(c["vs_faiss"]["byte_exact"] for c in cell["checks"]))
                elif a.role in CANON_ROLES:
                    cell["contract"] = "canonical (RN32 score, id tie-break)"
                    cell["contract_ok"] = bool(canon is not None and all(c["vs_canon"]["byte_exact"] for c in cell["checks"]))
                elif a.role == "faiss":
                    cell["contract"] = "reference"; cell["contract_ok"] = all(c["self"] for c in cell["checks"])
                else:
                    cell["contract"] = "native CertEx 0.1.0 (own contract)"
                    cell["contract_ok"] = None
                cell["status"] = "ok"
            except Exception:  # noqa: BLE001
                cell["status"] = "error"; cell["error"] = traceback.format_exc()[-3000:]
            rec["cells"][str(k)] = cell
            if a.role in ("v2ref", "v2canon", "v9ref"):
                try:
                    cell["dispatch_state"] = {str(kk): v for kk, v in idx.dispatch_state().items()}
                    cell["free_queries"] = list(getattr(tf, "FREE_QUERIES", [None]))
                    cell["props_cache"] = list(tf.props_stats()) if hasattr(tf, "props_stats") else None
                except Exception:  # noqa: BLE001
                    pass
            print(f"{a.role} k={k}: {cell.get('median_ms', float('nan')):.2f} ms {cell.get('status')} "
                  f"contract_ok={cell.get('contract_ok')}", flush=True)
            torch.cuda.empty_cache()
        rec["status"] = "ok"
    except Exception:  # noqa: BLE001
        rec["error"] = traceback.format_exc()
        print(rec["error"], flush=True)
    finally:
        rec["wall_s"] = time.perf_counter() - t_all
        tmp = out + ".tmp"
        with open(tmp, "w") as f:
            json.dump(rec, f, indent=1, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x))
        os.replace(tmp, out)


if __name__ == "__main__":
    main()

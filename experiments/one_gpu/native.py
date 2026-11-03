"""AnchorK against FAISS 1.8.0 and native fp32 baselines, one role per fresh process (breadth table, reproducibility
figure).

  python native.py --role {faiss,anchork,torch,cuvs} --data deep --metric ip --n 10000000 --nq 512 --qoff 5632 \
      --k 10 --run DIR

roles: faiss    FAISS 1.8.0 GpuIndexFlat{IP,L2}, fp32 storage (the reference)
       anchork  AnchorK, default settings (byte-identical to FAISS 1.8.0)
       torch    PyTorch fp32 matmul + torch.topk, chunked over columns within 30% of free memory, TF32 off
       cuvs     cuVS brute_force (fp32, inner_product or sqeuclidean), async memory pool (separate environment)
       faiss16, cuvs16: the same with fp16 storage (reduced-precision scoring; not exact)
Protocol: data load and index build untimed (reported); 1 cold call, 8 warm-up calls, 7 timed calls, host numpy in,
host numpy out, device synchronised around each call. All 16 outputs are saved to DIR/<role>_out.npz;
compare_native.py checks them against FAISS call 0 after every role has finished. Writes DIR/<role>.json.
"""
import argparse
import os
import sys
import time
import traceback

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from common import datasets, util  # noqa: E402


def load(data, metric, n, nq, qoff):
    if metric == "l2":                                # raw values, the official query file (not repeated)
        X, Q, meta = datasets.load_l2(data, n, nq + qoff, repeat=False)
    else:
        X, Q, meta = datasets.load(data, n, nq + qoff)
    if "query_note" in meta:
        raise RuntimeError(f"not enough distinct queries: {meta['query_note']}")
    X = np.ascontiguousarray(X[:n], dtype=np.float32)
    Q = np.ascontiguousarray(Q[qoff:qoff + nq], dtype=np.float32)
    assert len(Q) == nq and len(X) == n
    return X, Q, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", required=True, choices=("faiss", "anchork", "torch", "cuvs", "faiss16", "cuvs16"))
    ap.add_argument("--data", required=True)
    ap.add_argument("--metric", default="ip", choices=("ip", "l2"))
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--nq", type=int, default=512)
    ap.add_argument("--qoff", type=int, default=5632)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--run", required=True)
    ap.add_argument("--warm", type=int, default=8)
    ap.add_argument("--reps", type=int, default=7)
    a = ap.parse_args()
    os.makedirs(a.run, exist_ok=True)
    rec = {"role": a.role, "args": vars(a), "status": "error"}
    t_proc = time.perf_counter()
    try:
        if a.role in ("cuvs", "cuvs16"):
            import cupy as cp
            import rmm
            from rmm.allocators.cupy import rmm_cupy_allocator
            import cuvs
            from cuvs.neighbors import brute_force
            rmm.mr.set_current_device_resource(rmm.mr.CudaAsyncMemoryResource())
            cp.cuda.set_allocator(rmm_cupy_allocator)
            rec["cuvs"] = cuvs.__version__
            sync = cp.cuda.Device().synchronize
            rec["gpu"] = cp.cuda.runtime.getDeviceProperties(0)["name"].decode()
        else:
            import torch
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            rec.update(provenance=util.provenance(), gpu_start=util.gpu_check())
            sync = torch.cuda.synchronize
        X, Q, meta = load(a.data, a.metric, a.n, a.nq, a.qoff)
        rec["data"] = meta; rec["load_s"] = time.perf_counter() - t_proc
        d = X.shape[1]
        sync(); t0 = time.perf_counter()
        if a.role in ("faiss", "faiss16"):
            idx, _res = util.faiss_gpu_index(a.metric, d, X, fp16=a.role == "faiss16")
            search = lambda: idx.search(Q, a.k)  # noqa: E731
        elif a.role == "anchork":
            ak = util.load_anchork()
            rec["settings"] = {k: getattr(ak, k, None) for k in util.SETTINGS}
            idx = ak.index_cpu_to_all_gpus((ak.IndexFlatIP if a.metric == "ip" else ak.IndexFlatL2)(d), ngpu=1)
            idx.add(X)
            search = lambda: idx.search(Q, a.k)  # noqa: E731
        elif a.role == "torch":
            Xd = torch.from_numpy(X).cuda()
            xn = (Xd * Xd).sum(1) if a.metric == "l2" else None

            def search():
                q = torch.from_numpy(Q).cuda()
                N = len(Xd)
                free = torch.cuda.mem_get_info()[0]
                colch = max(a.k, min(N, int(free * 0.3) // (len(q) * 4)))
                bv = bi = None
                for c0 in range(0, N, colch):
                    S = q @ Xd[c0:c0 + colch].T
                    if a.metric == "l2":         # smallest ||x||^2 - 2 q.x (+ ||q||^2 added at the end)
                        S = xn[c0:c0 + colch][None, :] - 2 * S
                        v, i = torch.topk(S, min(a.k, S.shape[1]), dim=1, largest=False)
                    else:
                        v, i = torch.topk(S, min(a.k, S.shape[1]), dim=1)
                    i = i + c0
                    if bv is None:
                        bv, bi = v, i
                    else:
                        v_new, j = torch.topk(torch.cat([bv, v], 1), a.k, dim=1, largest=(a.metric != "l2"))
                        bi = torch.gather(torch.cat([bi, i], 1), 1, j); bv = v_new
                    del S
                if a.metric == "l2":
                    bv = bv + (q * q).sum(1, keepdim=True)
                return bv.cpu().numpy(), bi.cpu().numpy()
        else:
            Xd = cp.asarray(X.astype(np.float16) if a.role == "cuvs16" else X)
            index = brute_force.build(Xd, metric="inner_product" if a.metric == "ip" else "sqeuclidean")
            Qc = Q.astype(np.float16) if a.role == "cuvs16" else Q

            def search():
                q = cp.asarray(Qc)
                Dd, Id = brute_force.search(index, q, a.k)
                return cp.asnumpy(cp.asarray(Dd)), cp.asnumpy(cp.asarray(Id))
        sync(); rec["build_s"] = time.perf_counter() - t0
        Ds, Is, times = [], [], []
        for _ in range(1 + a.warm + a.reps):
            sync(); t0 = time.perf_counter()
            D, I = search()
            sync(); times.append(time.perf_counter() - t0)
            Ds.append(np.ascontiguousarray(D, np.float32)); Is.append(np.ascontiguousarray(I, np.int64))
        t = np.array(times)
        rec["call_s"] = t.tolist(); rec["cold_s"] = float(t[0])
        tt = t[1 + a.warm:] * 1e3
        rec["timed_mean_ms"] = float(tt.mean()); rec["timed_median_ms"] = float(np.median(tt))
        np.savez(os.path.join(a.run, f"{a.role}_out.npz"), D=np.stack(Ds), I=np.stack(Is))
        rec["status"] = "ok"
        print(f"{a.role} {a.data} Q{a.nq} K{a.k}: build {rec['build_s']:.2f}s cold {rec['cold_s']:.3f}s "
              f"timed median {rec['timed_median_ms']:.2f} ms", flush=True)
    except Exception:  # noqa: BLE001
        rec["error"] = traceback.format_exc(); print(rec["error"], flush=True)
    finally:
        rec["process_s"] = time.perf_counter() - t_proc
        util.jdump(os.path.join(a.run, f"{a.role}.json"), rec)


if __name__ == "__main__":
    main()

"""Complete near-duplicate job on AnchorK or on FAISS 1.8.0, one method per process.

  python dedup.py --method {faiss,anchork} --data datacomp --n 12800000 --kcap 100 --batch 16384 --out DIR

Every index row is a query, in batches of --batch rows; the top --kcap neighbours are kept. Timing: load_s (host
read) is reported but is not job time; build_s = index construction + add (AnchorK: includes its calibration);
calls = every search call (first-use compilation and probes happen inside the first call); total_s = build_s +
sum(calls). D / I are streamed to memmaps under ANCHORK_SCRATCH outside the timed calls and hashed at the end
(sha256 of the D bits and of I), so two methods can be compared byte for byte. --part / --parts give one process a
contiguous share of the query batches (multi-GPU job, dedup_multi.sh). Writes DIR/<method>[_p<i>of<n>].json.
"""
import argparse
import os
import sys
import time

T0 = time.perf_counter()
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np  # noqa: E402

from common import datasets, paths, util  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=("faiss", "anchork"))
    ap.add_argument("--data", default="datacomp")
    ap.add_argument("--n", type=int, default=12_800_000)
    ap.add_argument("--kcap", type=int, default=100)
    ap.add_argument("--batch", type=int, default=16384)
    ap.add_argument("--rows", type=int, default=0, help="smoke: only the first rows as queries")
    ap.add_argument("--part", type=int, default=0, help="multi-GPU: this process's contiguous share of the queries")
    ap.add_argument("--parts", type=int, default=1)
    ap.add_argument("--out", required=True)
    ap.add_argument("--scratch", default=os.path.join(paths.SCRATCH, "dedup"))
    a = ap.parse_args()
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    os.makedirs(a.out, exist_ok=True)
    tag = f"{a.method}" + (f"_p{a.part}of{a.parts}" if a.parts > 1 else "")
    od = os.path.join(a.scratch, f"{a.data}_{a.n}_{a.rows}_{tag}")
    os.makedirs(od, exist_ok=True)
    rec = {"method": a.method, "args": vars(a), "provenance": util.provenance(), "gpu_start": util.gpu_check(),
           "status": "error"}
    try:
        tl = time.perf_counter()
        X, _, meta = datasets.load(a.data, a.n, 1)
        X = np.ascontiguousarray(X, dtype=np.float32)
        Q = X if not a.rows else X[:a.rows]
        if a.parts > 1:                           # whole batches per part, contiguous, in query order
            nb = -(-len(Q) // a.batch)
            b0, b1 = (nb * a.part) // a.parts, (nb * (a.part + 1)) // a.parts
            rec["query_rows"] = [b0 * a.batch, min(len(Q), b1 * a.batch)]
            Q = Q[b0 * a.batch:b1 * a.batch]
        rec["load_s"] = time.perf_counter() - tl
        rec["dataset"] = meta
        d = X.shape[1]
        nv = None
        try:                                      # NVML energy counter of this job's GPU (mJ), whole build + calls
            import pynvml
            pynvml.nvmlInit()
            nv = pynvml.nvmlDeviceGetHandleByUUID("GPU-" + str(torch.cuda.get_device_properties(0).uuid))
            e0 = pynvml.nvmlDeviceGetTotalEnergyConsumption(nv)
        except Exception as e:  # noqa: BLE001
            rec["energy_error"] = repr(e); nv = None
        torch.cuda.synchronize(); t0 = time.perf_counter()
        if a.method == "faiss":
            idx, _res = util.faiss_gpu_index("ip", d, X)
        else:
            tf = util.load_anchork()
            rec["settings"] = {k: getattr(tf, k, None) for k in util.SETTINGS}
            idx = tf.index_cpu_to_all_gpus(tf.IndexFlatIP(d), ngpu=1); idx.add(X)
        torch.cuda.synchronize(); rec["build_s"] = time.perf_counter() - t0
        kc = a.kcap
        Dm = np.lib.format.open_memmap(f"{od}/D.npy", mode="w+", dtype=np.float32, shape=(len(Q), kc))
        Im = np.lib.format.open_memmap(f"{od}/I.npy", mode="w+", dtype=np.int64, shape=(len(Q), kc))
        calls = []
        for b0 in range(0, len(Q), a.batch):
            q = np.ascontiguousarray(Q[b0:b0 + a.batch])
            torch.cuda.synchronize(); tc = time.perf_counter()
            D, I = idx.search(q, kc)
            torch.cuda.synchronize(); dt = time.perf_counter() - tc
            Dm[b0:b0 + len(q)] = D; Im[b0:b0 + len(q)] = I
            calls.append(dt)
            if len(calls) % 50 == 1:
                print(f"{a.method} call {len(calls)} rows {b0}+{len(q)}: {dt:.3f}s", flush=True)
        Dm.flush(); Im.flush()
        if nv is not None:
            rec["energy_J"] = (pynvml.nvmlDeviceGetTotalEnergyConsumption(nv) - e0) / 1e3
        rec["calls_s_list"] = calls
        rec["n_calls"] = len(calls)
        rec["first_call_s"] = calls[0]
        rec["calls_s"] = float(sum(calls))
        rec["steady_call_median_s"] = float(np.median(calls[1:])) if len(calls) > 1 else None
        rec["total_s"] = rec["build_s"] + rec["calls_s"]
        rec["sha256_D"] = util.sha(np.asarray(Dm).view(np.uint32)); rec["sha256_I"] = util.sha(np.asarray(Im))
        rec["status"] = "ok"
        print(f"{a.method}: build {rec['build_s']:.1f}s first {rec['first_call_s']:.1f}s calls {rec['calls_s']:.1f}s "
              f"total {rec['total_s']:.1f}s shaD {rec['sha256_D'][:12]} shaI {rec['sha256_I'][:12]}", flush=True)
    except Exception:  # noqa: BLE001
        import traceback
        rec["error"] = traceback.format_exc(); print(rec["error"], flush=True)
    finally:
        rec["wall_process_s"] = time.perf_counter() - T0
        util.jdump(os.path.join(a.out, f"{tag}.json"), rec)


if __name__ == "__main__":
    main()

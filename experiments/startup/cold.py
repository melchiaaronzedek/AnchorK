"""Start-up cost and amortisation: one role in a fresh process, one (nq, K) cell.

  python cold.py --role {faiss,anchork} --data deep --metric ip --n 10000000 --nq 512 --qoff 5632 --k 10 --run DIR

Data loading is untimed; then, timed separately:
  setup_s   index construction + add (AnchorK: includes its calibration and hardware probes)
  cold_s    the first search call (includes kernel compilation, first-shape probes, graph capture)
  warm      8 warm-up calls, then 7 timed calls (torch.cuda.synchronize around each; host numpy in and out)
  all16_s   cold + 8 warm + 7 timed calls;  total_s = setup_s + all16_s
All 16 outputs are saved (DIR/<role>_out.npz); compare_cold.py checks every one against FAISS's call 0 after both
roles of a pair have finished, so no reference is read inside a timed role. Writes DIR/<role>.json.
"""
import argparse
import os
import sys
import time
import traceback

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "one_gpu"))
from common import util  # noqa: E402
from role import load_data  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", required=True, choices=("faiss", "anchork"))
    ap.add_argument("--data", required=True)
    ap.add_argument("--metric", default="ip")
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--nq", type=int, required=True)
    ap.add_argument("--qoff", type=int, default=5632)
    ap.add_argument("--k", type=int, required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--warm", type=int, default=8)
    ap.add_argument("--reps", type=int, default=7)
    a = ap.parse_args()
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    os.makedirs(a.run, exist_ok=True)
    out = os.path.join(a.run, f"{a.role}.json")
    rec = {"role": a.role, "args": vars(a), "status": "error",
           "provenance": util.provenance({"role": a.role}), "gpu_start": util.gpu_check()}
    t_proc = time.perf_counter()
    try:
        X, Q, meta = load_data(a.data, a.metric, a.n, a.nq, a.qoff)
        rec["data"] = meta; rec["load_s"] = time.perf_counter() - t_proc
        d = X.shape[1]
        torch.cuda.synchronize(); t0 = time.perf_counter()
        if a.role == "faiss":
            idx, _res = util.faiss_gpu_index(a.metric, d, X)
        else:
            tf = util.load_anchork()
            rec["settings"] = {k: getattr(tf, k, None) for k in util.SETTINGS}
            host = (tf.IndexFlatIP if a.metric == "ip" else tf.IndexFlatL2)(d)
            idx = tf.index_cpu_to_all_gpus(host, ngpu=1); idx.add(X)
        torch.cuda.synchronize(); rec["setup_s"] = time.perf_counter() - t0
        Ds, Is, times = [], [], []
        for j in range(1 + a.warm + a.reps):
            torch.cuda.synchronize(); t0 = time.perf_counter()
            D, I = idx.search(Q, a.k)
            torch.cuda.synchronize(); times.append(time.perf_counter() - t0)
            Ds.append(np.ascontiguousarray(D, np.float32)); Is.append(np.ascontiguousarray(I, np.int64))
        t = np.array(times)
        rec["call_s"] = t.tolist()
        rec["cold_s"] = float(t[0])
        rec["timed_mean_ms"] = float(t[1 + a.warm:].mean() * 1e3)
        rec["timed_median_ms"] = float(np.median(t[1 + a.warm:]) * 1e3)
        rec["all16_s"] = float(t.sum())
        rec["total_s"] = rec["setup_s"] + rec["all16_s"]
        np.savez(os.path.join(a.run, f"{a.role}_out.npz"), D=np.stack(Ds), I=np.stack(Is))
        if a.role == "anchork":
            try:
                rec["last_stats"] = {k: v for k, v in (idx.last_stats or {}).items() if not k.startswith("_")}
            except Exception:  # noqa: BLE001
                pass
        rec["status"] = "ok"
        print(f"{a.role} {a.data} Q{a.nq} K{a.k}: setup {rec['setup_s']:.2f}s cold {rec['cold_s']:.3f}s "
              f"timed mean {rec['timed_mean_ms']:.2f} ms all16 {rec['all16_s']:.2f}s total {rec['total_s']:.2f}s",
              flush=True)
    except Exception:  # noqa: BLE001
        rec["error"] = traceback.format_exc()
        print(rec["error"], flush=True)
    finally:
        rec["process_s"] = time.perf_counter() - t_proc
        util.jdump(out, rec)


if __name__ == "__main__":
    main()

"""TwinFlat with TieEmu (code/twinflat_tieemu) vs FAISS GpuIndexFlatIP, bit for bit, EMULATE off / on / auto.

  python test_integration.py --data datacomp --n 1000000 --nq 10000 --k 10,100 --pkg twinflat_tieemu --tag NAME
"""
import argparse
import importlib
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..")); sys.path.insert(0, os.path.join(HERE, "..", "bench"))
import faiss  # noqa: E402
import data as _data  # noqa: E402
import prov  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--nq", type=int, default=10000)
    ap.add_argument("--k", default="10,100")
    ap.add_argument("--modes", default="off,on,auto")
    ap.add_argument("--pkg", default="twinflat_tieemu")
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--fallback", default=None, help="twinflat FALLBACK (index | bfknn | auto)")
    ap.add_argument("--ref", default="index", help="FAISS reference: index (own GpuIndexFlatIP) | bfknn (bfKnn on "
                    "TwinFlat's fp32 copy, FAISS's own routine, when memory is short)")
    a = ap.parse_args()
    tf = importlib.import_module(a.pkg)
    if a.fallback:
        tf.FALLBACK = a.fallback
    X, Q, meta = _data.load(a.data, a.n, a.nq)
    fidx = None
    if a.ref == "index":
        res = faiss.StandardGpuResources()
        cfg = faiss.GpuIndexFlatConfig(); cfg.device = 0
        fidx = faiss.GpuIndexFlatIP(res, X.shape[1], cfg); fidx.add(X)
    cpu = tf.IndexFlatIP(X.shape[1]); cpu.add(X)
    out = {"provenance": prov.provenance({"experiment": "tie_emulation/integration", "pkg": a.pkg}),
           "dataset": meta.get("dataset"), "n": a.n, "nq": len(Q), "runs": []}
    for mode in a.modes.split(","):
        tf.EMULATE = mode
        g = tf.index_cpu_to_gpu(None, 0, cpu)
        g.search(Q[:1024], 10)                         # build + calibrate + warm-up
        out.setdefault("calibration", {})[mode] = g.calibration
        for k in [int(x) for x in a.k.split(",")]:
            tf_ = []
            for rep in range(a.reps + 1):              # first call: auto-dispatch probe
                t = time.perf_counter(); D, I = g.search(Q, k); tf_.append(time.perf_counter() - t)
            st = dict(g.last_stats)
            if fidx is not None:
                srch = lambda: fidx.search(Q, k)  # noqa: E731
            else:                                  # FAISS's bfKnn on TwinFlat's fp32 copy, FAISS's own call shape
                srch = lambda: g._faiss_on_shards(Q, k)  # noqa: E731
            t = time.perf_counter(); Df, If = srch(); t_f = time.perf_counter() - t
            t = time.perf_counter(); Df, If = srch(); t_f = min(t_f, time.perf_counter() - t)
            same = bool(np.array_equal(D.view(np.int32), Df.view(np.int32)) and np.array_equal(I, If))
            bad = int((~((D.view(np.int32) == Df.view(np.int32)) & (I == If)).all(1)).sum())
            r = {"mode": mode, "k": k, "identical": same, "rows_differing": bad, "twinflat_s": min(tf_[1:]),
                 "first_call_s": tf_[0], "faiss_s": t_f, "speedup": t_f / min(tf_[1:]),
                 "delegated_rows": st.get("delegated_rows"), "emulated_rows": st.get("emulated_rows"),
                 "fallback_s": st.get("fallback"), "tail_rows": st.get("tail_rows"),
                 "phases": {p_: st.get(p_) for p_ in ("h2d", "quantize", "score", "select", "rescore", "assemble",
                                                       "fallback", "d2h")},
                 "emu_choice": {str(k_): v_ for k_, v_ in g._shards[0].emu_choice.items()} if g._shards else None,
                 "ref": a.ref}
            out["runs"].append(r)
            print(f"{mode} k={k}: identical={same} ({bad} rows differ) twinflat {r['twinflat_s']*1e3:.0f} ms "
                  f"FAISS {t_f*1e3:.0f} ms x{r['speedup']:.2f} delegated {r['delegated_rows']} emulated "
                  f"{r['emulated_rows']} fallback {r['fallback_s']}", flush=True)
            prov.write("tie_emulation", f"integration_{a.tag}", out)
        del g
        import torch; torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

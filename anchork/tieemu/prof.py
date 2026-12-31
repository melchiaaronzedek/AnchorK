"""Phase timing of TieEmu vs FAISS on one dataset slice (all rows emulated).

  python prof.py --data datacomp --n 2000000 --nq 1024 --k 10,100,1000 --tag NAME
"""
import argparse
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "bench"))
sys.path.insert(0, os.path.join(HERE, ".."))
import faiss  # noqa: E402
import data as _data  # noqa: E402
import prov  # noqa: E402
import tieemu  # noqa: E402


VARIANTS = {"ref": dict(mode="ref"), "emu": dict(mode="emu"), "emu32": dict(mode="emu", half=False),
            
            "noskip": dict(mode="emu", skip=False), "chain_ragged": dict(mode="emu", ragged="chain"), "sgemm_ragged": dict(mode="emu", ragged="sgemm"), "faiss_ragged": dict(mode="emu", ragged="faiss"), "nopre": dict(mode="emu", prefetch=False), "pre": dict(mode="emu", prefetch=True),
            "allexact": dict(mode="emu", allexact=True), "allexact_noskip": dict(mode="emu", allexact=True, skip=False),
            "nopre_noskip": dict(mode="emu", prefetch=False, skip=False)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--nq", type=int, default=1024)
    ap.add_argument("--k", default="10,100,1000")
    ap.add_argument("--rows_per_pass", default="256")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--variants", default="ref,emu")
    a = ap.parse_args()
    X, Q, meta = _data.load(a.data, a.n, a.nq)
    Q = np.ascontiguousarray(Q[:a.nq])
    dev = torch.device("cuda:0")
    Xg = torch.from_numpy(X).to(dev); Qg = torch.from_numpy(Q).to(dev)
    res = faiss.StandardGpuResources()
    cfg = faiss.GpuIndexFlatConfig(); cfg.device = 0
    fidx = faiss.GpuIndexFlatIP(res, X.shape[1], cfg); fidx.add(X)
    emu = tieemu.TieEmu(Xg)
    out = {"provenance": prov.provenance({"experiment": "tie_emulation/prof"}), "dataset": meta.get("dataset"),
           "n": a.n, "nq": len(Q), "d": X.shape[1], "runs": []}
    for k in [int(x) for x in a.k.split(",")]:
        fidx.search(Q, k)
        t = time.perf_counter(); Df, If = fidx.search(Q, k); tf = time.perf_counter() - t
        for rp in [int(x) for x in a.rows_per_pass.split(",")]:
            run = {"k": k, "rows_per_pass": rp, "faiss_s": tf}
            for mode in a.variants.split(","):
                kw = dict(VARIANTS[mode], rows_per_pass=rp)
                emu.search(Qg, k, **kw)
                torch.cuda.synchronize(); t = time.perf_counter()
                De, Ie, st = emu.search(Qg, k, **kw)
                torch.cuda.synchronize(); te = time.perf_counter() - t
                _, _, stt = emu.search(Qg, k, timing=True, **kw)
                ok = bool(np.array_equal(De.cpu().numpy().view(np.int32), Df.view(np.int32))
                          and np.array_equal(Ie.cpu().numpy(), If))
                run[mode] = {"seconds": te, "identical": ok, "time": stt["time"],
                             **{k_: v for k_, v in st.items() if k_ not in ("time",)}}
                print(f"k={k} rp={rp} {mode}: {te*1e3:.1f} ms (faiss {tf*1e3:.1f}) identical={ok} "
                      f"phases={ {k_: round(v*1e3, 1) for k_, v in stt['time'].items()} } "
                      + (f"fma/row {st['fma']/len(Q):.0f} (batched {st['fma_batched']/len(Q):.0f}) undecided/row "
                         f"{st['undecided']/len(Q):.0f} steps processed {st['steps_processed']/len(Q):.0f} skipped "
                         f"{st['steps_skipped']/len(Q):.0f}" f" E_mean {st['E_mean']:.2e} prefetched/row {st.get('prefetched_per_row', 0):.0f}" if mode != 'ref' else ''), flush=True)
            out["runs"].append(run)
            prov.write("tie_emulation", f"prof_{a.tag}", out)


if __name__ == "__main__":
    main()

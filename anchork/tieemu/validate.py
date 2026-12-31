"""Exhaustive check of TieEmu against FAISS 1.8 GpuIndexFlatIP (fp32): every row of every query batch, bit for bit
(D as int32 bit patterns, I exactly), over datasets x index sizes x k.

  python validate.py --data datacomp --n 262144,1000000 --nq 4096 --k 1,10,100 [--modes emu,ref] --tag NAME

Query batches are whole 512-row FAISS query tiles (nq rounded up), so every row gets FAISS's full-tile score bits.
Writes results/tie_emulation/validate_<tag>.json.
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

torch.backends.cuda.matmul.allow_tf32 = False


VARIANTS = {"ref": dict(mode="ref"), "emu": dict(mode="emu"), "emu32": dict(mode="emu", half=False),
            
            "noskip": dict(mode="emu", skip=False), "chain_ragged": dict(mode="emu", ragged="chain"), "sgemm_ragged": dict(mode="emu", ragged="sgemm"), "faiss_ragged": dict(mode="emu", ragged="faiss"), "nopre": dict(mode="emu", prefetch=False), "pre": dict(mode="emu", prefetch=True),
            "allexact": dict(mode="emu", allexact=True), "allexact_noskip": dict(mode="emu", allexact=True, skip=False),
            "nopre_noskip": dict(mode="emu", prefetch=False, skip=False)}


def tie_rows(D):
    """rows with two equal scores among the k returned (FAISS's internal order decides them)"""
    return int(((D[:, 1:] == D[:, :-1]).any(1)).sum()) if D.shape[1] > 1 else 0


def compare(Df, If, De, Ie):
    same_d = (De.view(np.int32) == Df.view(np.int32)) if De.dtype == np.float32 else (De == Df)
    same = same_d & (Ie == If)
    bad = np.nonzero(~same.all(1))[0]
    return bad, same


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--n", required=True, help="comma list of index sizes (prefix slices)")
    ap.add_argument("--nq", type=int, default=4096)
    ap.add_argument("--k", default="1,10,32,64,100,128,256,512,1000,1024")
    ap.add_argument("--modes", default="emu")
    ap.add_argument("--qsource", default="dataset")
    ap.add_argument("--rows_per_pass", type=int, default=1024)
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()
    ns = [int(float(x)) for x in a.n.split(",")]
    ks = [int(x) for x in a.k.split(",")]
    modes = a.modes.split(",")
    nq = -(-a.nq // 512) * 512
    t0 = time.time()
    X, Q, meta = _data.load(a.data, max(ns), nq, a.qsource)
    nq = len(Q) // 512 * 512 if len(Q) >= 512 else len(Q)
    Q = np.ascontiguousarray(Q[:nq])
    print(f"loaded {a.data}: X {X.shape} Q {Q.shape} in {time.time()-t0:.0f}s", flush=True)
    dev = torch.device("cuda:0")
    Xg = torch.from_numpy(X).to(dev)
    Qg = torch.from_numpy(Q).to(dev)
    out = {"provenance": prov.provenance({"experiment": "tie_emulation/validate"}), "dataset": meta.get("dataset"),
           "meta": {k_: v for k_, v in meta.items() if k_ != "ready"}, "nq": nq, "runs": []}
    path = None
    for n in ns:
        res = faiss.StandardGpuResources()
        cfg = faiss.GpuIndexFlatConfig(); cfg.device = 0
        fidx = faiss.GpuIndexFlatIP(res, X.shape[1], cfg)
        fidx.add(X[:n])
        emu = tieemu.TieEmu(Xg[:n])
        for k in ks:
            if k > n:
                continue
            torch.cuda.synchronize()
            t = time.perf_counter(); Df, If = fidx.search(Q, k); tf = time.perf_counter() - t
            t = time.perf_counter(); Df, If = fidx.search(Q, k); tf = min(tf, time.perf_counter() - t)
            run = {"n": n, "k": k, "tile_cols": emu.tile_cols, "n_tiles": emu.n_tiles,
                   "n_mod_tile": n % emu.tile_cols, "faiss_s": tf, "faiss_tie_rows": tie_rows(Df)}
            for mode in modes:
                kw = dict(VARIANTS[mode], rows_per_pass=a.rows_per_pass)
                De, Ie, st = emu.search(Qg, k, **kw)
                torch.cuda.synchronize()
                t = time.perf_counter()
                De, Ie, st = emu.search(Qg, k, **kw)
                torch.cuda.synchronize()
                te = time.perf_counter() - t
                De, Ie = De.cpu().numpy(), Ie.cpu().numpy()
                bad, same = compare(Df, If, De, Ie)
                r = {"seconds": te, "rows_mismatch": int(len(bad)), "rows": nq, **st}
                if len(bad):
                    r["first_bad"] = []
                    for b in bad[:5]:
                        j = np.nonzero(~same[b])[0]
                        r["first_bad"].append({"row": int(b), "positions": j[:10].tolist(),
                                               "faiss": [[float(Df[b, x]), int(If[b, x])] for x in j[:5]],
                                               "emu": [[float(De[b, x]), int(Ie[b, x])] for x in j[:5]]})
                if mode != "ref":
                    c = emu.last_counts.cpu().numpy()
                    r["fma_per_row_pct"] = {p: float(np.percentile(c[:, 1], p)) for p in (50, 90, 99, 100)}
                    r["undecided_per_row_pct"] = {p: float(np.percentile(c[:, 0], p)) for p in (50, 90, 99, 100)}
                run[mode] = r
                print(f"n={n:,} k={k} tiles={emu.n_tiles} mode={mode}: mismatched rows {len(bad)}/{nq} "
                      f"faiss {tf*1e3:.1f} ms emu {te*1e3:.1f} ms"
                      + (f" fma/row {st['fma_per_row']:.1f} max {st['fma_row_max']} undecided {st['undecided']}"
                         f" hits {st['hits']}" if mode != 'ref' else ""), flush=True)
            out["runs"].append(run)
            path = prov.write("tie_emulation", f"validate_{a.tag}", out)
        del fidx, res, emu
        torch.cuda.empty_cache()
    tot = sum(r[m]["rows_mismatch"] for r in out["runs"] for m in modes if m in r)
    out["total_rows_mismatch"] = tot
    out["total_rows_checked"] = sum(r[m]["rows"] for r in out["runs"] for m in modes if m in r)
    path = prov.write("tie_emulation", f"validate_{a.tag}", out)
    print(f"TOTAL mismatched rows {tot} of {out['total_rows_checked']} -> {path}", flush=True)


if __name__ == "__main__":
    main()

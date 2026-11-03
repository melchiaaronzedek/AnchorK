"""Replica scaling on one node: one method per process, G = the visible GPUs.

  python scale.py --method {faiss_rep,faiss_shard,anchork} --dataset deep --n 100000000 \
      --cells 100000:10,100000:100,100000:1000 --refdir SCRATCH_DIR --out OUT.json [--energy 30]

Methods:
  faiss_rep    FAISS 1.8.0 IndexReplicas (index_cpu_to_all_gpus; GpuIndexFlatIP at G = 1). Writes the 'rep'
               reference of every cell to --refdir.
  faiss_shard  FAISS 1.8.0 IndexShards (co.shard = True). Writes the 'shard' reference.
  anchork      AnchorK, one worker process per GPU (replicas), compared with 'rep'.
AnchorK protocol: package defaults except AUTO_DISPATCH = False and WARM_KERNELS = False (every row answered by
AnchorK itself); warm calls until its per-bucket choices have settled (<= 12) + 2; 7 timed calls; every timed output
compared with the FAISS reference of its layout (D bits, I, order). FAISS: 1 warm + 7 timed calls, its timed outputs
compared with each other.
--energy S: after the timed calls of a cell, back-to-back calls for >= S seconds (>= 3 calls) with NVML sampled in a
separate process (sampler.py, 100 Hz, plus the total-energy counter); 6 s idle window before the loop; every loop
output is byte-checked too. Output: one JSON per method, rewritten after every cell.
"""
import argparse
import gc
import os
import sys
import time
import traceback

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from common import datasets, util  # noqa: E402
import scaling_common as SC  # noqa: E402
import torch  # noqa: E402
import faiss  # noqa: E402

# settings of the scaling runs (all other settings: package defaults)
ANCHORK_SETTINGS = {"THRESHOLD": None, "AUTO_DISPATCH": False, "LOWP_COPY": "auto", "WARM_KERNELS": False,
                    "TILE_ATOMIC": "auto", "EMULATE": "auto"}
torch.backends.cuda.matmul.allow_tf32 = False
WARM_MAX = 12


def sync_all():
    for i in range(torch.cuda.device_count()):
        torch.cuda.synchronize(i)


def call(idx, Q, k):
    sync_all(); t = time.perf_counter(); o = idx.search(Q, k); sync_all()
    return time.perf_counter() - t, o


def energy_loop(sampler, idx, Q, k, secs, check):
    """idle window, then back-to-back calls for >= secs (>= 3 calls); returns the energy record"""
    idle = sampler.idle(6.0)
    iv, n_ok, n = [], 0, 0
    t_start = time.time()
    while n < 3 or time.time() - t_start < secs:
        sync_all(); a = time.time(); o = idx.search(Q, k); sync_all(); b = time.time()
        iv.append((a, b)); n += 1
        n_ok += int(check(o))
        del o
    win = sampler.window(iv)
    nq = len(Q)
    es = SC.energy_summary(win, n, idle)
    es.update(calls=n, loop_s=iv[-1][1] - iv[0][0], identical_calls=n_ok, queries_per_call=nq,
              J_per_query_counter=es.get("J_per_call_counter", 0) / nq if "J_per_call_counter" in es else None,
              J_per_query_above_idle=(es.get("J_per_call_above_idle") / nq) if es.get("J_per_call_above_idle") else None,
              call_s=[b - a for a, b in iv])
    return es


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=["faiss_rep", "faiss_shard", "anchork"])
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--cells", required=True)
    ap.add_argument("--reps", type=int, default=7)
    ap.add_argument("--energy", type=float, default=0.0)
    ap.add_argument("--refdir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    os.makedirs(a.refdir, exist_ok=True)
    G = torch.cuda.device_count()
    cells = [(int(float(c.split(":")[0])), int(c.split(":")[1])) for c in a.cells.split(",") if c]
    layout = "shard" if a.method == "faiss_shard" else "rep"
    t0 = time.time()
    X, Qall, meta = datasets.load_scaling(a.dataset, a.n, max(nq for nq, _ in cells))
    n, d = X.shape
    rec = {"provenance": util.provenance({"method": a.method, "tag": a.tag}),
           "method": a.method, "layout": layout, "dataset": meta.get("dataset"), "query": meta.get("query"), "n": n,
           "d": d, "G": G, "gpu_uuids": SC.gpu_uuids(), "cells_planned": cells, "reps": a.reps, "tag": a.tag,
           "energy_s": a.energy, "load_s": time.time() - t0, "gpu_idle_check": SC.gpu_idle_check(wait_s=120),
           "cells": []}
    print(f"[{a.method}] {meta.get('dataset')} n={n} d={d} G={G} layout={layout} cells={cells}", flush=True)
    sampler = SC.Sampler(f"scale_{a.method}", rec["gpu_uuids"]) if a.energy > 0 else None

    def ref(nq, k):
        return np.load(f"{a.refdir}/{layout}_D_nq{nq}_k{k}.npy"), np.load(f"{a.refdir}/{layout}_I_nq{nq}_k{k}.npy")

    try:
        if a.method.startswith("faiss"):
            tb = time.perf_counter()
            if G == 1:
                res = faiss.StandardGpuResources(); cfg = faiss.GpuIndexFlatConfig(); cfg.device = 0
                idx = faiss.GpuIndexFlatIP(res, d, cfg); idx.add(X)
            elif layout == "rep":
                idx = faiss.index_cpu_to_all_gpus(faiss.IndexFlatIP(d), ngpu=G); idx.add(X)
            else:
                co = faiss.GpuMultipleClonerOptions(); co.shard = True
                idx = faiss.index_cpu_to_all_gpus(faiss.IndexFlatIP(d), co=co, ngpu=G); idx.add(X)
                nt = [int(faiss.downcast_index(idx.at(i)).ntotal) for i in range(idx.count())]
                exp = [n * (i + 1) // G - n * i // G for i in range(G)]
                rec["shard_ntotal"] = nt
                assert nt == exp, (nt, exp)
            rec["build_s"] = time.perf_counter() - tb
            rec["index_class"] = type(idx).__name__
            for nq, k in cells:
                Q = np.ascontiguousarray(Qall[:nq])
                cell = {"nq": nq, "k": k}
                idx.search(Q, k)
                ts, outs = [], []
                for _ in range(a.reps):
                    t, o = call(idx, Q, k); ts.append(t); outs.append(o)
                D0, I0 = outs[0]
                cell["self_identical_calls"] = int(sum(bool(util.same_rows(o[0], o[1], D0, I0).all()) for o in outs))
                np.save(f"{a.refdir}/{layout}_D_nq{nq}_k{k}.npy", D0); np.save(f"{a.refdir}/{layout}_I_nq{nq}_k{k}.npy", I0)
                del outs
                cell["time"] = util.tstats(ts)
                cell["rows_tied_in_topk"] = int((D0[:, 1:] == D0[:, :-1]).any(1).sum())
                if sampler is not None:
                    cell["energy"] = energy_loop(sampler, idx, Q, k, a.energy,
                                                 lambda o: bool(util.same_rows(o[0], o[1], D0, I0).all()))
                rec["cells"].append(cell)
                util.jdump(a.out, rec)
                print(f"[{a.method}] G={G} nq={nq} k={k}: {np.median(ts)*1e3:.1f} ms (self-identical "
                      f"{cell['self_identical_calls']}/{a.reps})"
                      + (f" energy {cell['energy'].get('J_per_call_counter', 0):.0f} J/call" if 'energy' in cell else ""),
                      flush=True)
                del D0, I0; gc.collect()
            rec["wall_s"] = time.time() - t0
            util.jdump(a.out, rec)
            return

        mod = util.load_anchork()                  # one worker process per GPU
        mod.REPLICA_MODE = "process"
        for k_, v in ANCHORK_SETTINGS.items():
            setattr(mod, k_, v)
        mod.TOPK_KERNEL = mod.DEFAULT_TOPK
        mod.AUTO_DISPATCH = False
        mod.LOG = True
        tb = time.perf_counter()
        idx = mod.index_cpu_to_all_gpus(mod.IndexFlatIP(d), ngpu=G)
        idx.add(X)
        for k in sorted({k for _, k in cells}):
            idx._ready(k)
        rec["build_s"] = time.perf_counter() - tb
        rec["index_class"] = type(idx).__name__
        rec["mode"] = getattr(idx, "mode", None)
        rec["replica_mode"] = getattr(idx, "replica_mode", "thread" if G > 1 else "single")
        rec["calibration_ok"] = [c_.get("ok") if isinstance(c_, dict) else None for c_ in (idx.calibration or [])]
        print(f"[{a.method}] built {rec['index_class']} mode {rec['mode']} in {rec['build_s']:.1f}s", flush=True)

        def stats():
            s = idx.last_stats
            keep = ("wall_s", "delegated_rows", "tie_rows", "rows_by_path", "faiss_rows_by_reason", "ipc",
                    "worker_wall_s", "tdtr_answered_rows", "tdtr_all_answered_rows", "pieces_s", "merge_s",
                    "per_piece_wall_s")
            return {k_: s.get(k_) for k_ in keep if k_ in s}

        for nq, k in cells:
            Q = np.ascontiguousarray(Qall[:nq])
            cell = {"nq": nq, "k": k}
            try:
                D0, I0 = ref(nq, k)
                warm, wst, nw = [], [], 0
                while True:
                    t, _ = call(idx, Q, k); warm.append(t); wst.append(stats()); nw += 1
                    if idx._twin_settled(k) or nw >= WARM_MAX:
                        break
                settled = bool(idx._twin_settled(k))
                for _ in range(2):
                    t, _ = call(idx, Q, k); warm.append(t); wst.append(stats())
                ts, ok, cst = [], [], []
                for _ in range(a.reps):
                    t, (D, I) = call(idx, Q, k)
                    ts.append(t); ok.append(int(util.same_rows(D, I, D0, I0).sum())); cst.append(stats())
                    del D, I
                cell.update(time=util.tstats(ts), warm_s=warm, warm_stats=wst, settled=settled, call_stats=cst,
                            rows_ok_each_call=ok, byte_identical_calls=int(sum(x == nq for x in ok)),
                            rows_checked=int(nq * a.reps), rows_differing=int(sum(nq - x for x in ok)))
                if sampler is not None:
                    cell["energy"] = energy_loop(sampler, idx, Q, k, a.energy,
                                                 lambda o: bool(util.same_rows(o[0], o[1], D0, I0).all()))
                print(f"[{a.method}] G={G} nq={nq} k={k}: {np.median(ts)*1e3:.1f} ms, identical "
                      f"{cell['byte_identical_calls']}/{a.reps}, warm {len(warm)} settled {settled}, paths "
                      f"{cst[-1].get('rows_by_path')} faiss {cst[-1].get('faiss_rows_by_reason')}"
                      + (f" energy {cell['energy'].get('J_per_call_counter', 0):.0f} J/call ident "
                         f"{cell['energy']['identical_calls']}/{cell['energy']['calls']}" if 'energy' in cell else ""),
                      flush=True)
                del D0, I0
            except Exception as e:  # noqa: BLE001
                cell["error"] = f"{type(e).__name__}: {e}"; cell["traceback"] = traceback.format_exc()
                print(f"[{a.method}] ERROR", cell["error"], flush=True)
            rec["cells"].append(cell)
            util.jdump(a.out, rec)
            gc.collect()
        rec["shape_events_parent"] = list(getattr(mod, "SHAPE_EVENTS", []))
        rec["wall_s"] = time.time() - t0
        util.jdump(a.out, rec)
        if hasattr(idx, "close"):
            idx.close()
    finally:
        if sampler is not None:
            sampler.stop()


if __name__ == "__main__":
    main()

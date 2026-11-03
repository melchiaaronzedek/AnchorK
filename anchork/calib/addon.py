"""Hardware probes installed into calibrate() (install(mod) is called when the package is imported).

calibrate(shard) first runs, on the shard's GPU:
  (a) probe_heights: the cuBLAS accumulation probe (calib_probe.py) at every row class the package can launch up to
      1024 rows (16, 32, ..., 1024) and the full batch, plus the raw one-row GEMM. Low-precision score GEMMs are
      never launched with fewer than LOWP_ROWS_MIN rows, so the one-row verdict is recorded but does not fail the
      calibration; every launched height must pass. Heights above 1024 other than the batch are probed at first use
      by the call-time guard (SHAPE_PROBE = shape_probe.shape_probe, SHAPE_GUARD = "probe");
  (b) the fused-kernel probe (fused_shard.py) over every configuration the shard can launch. If the fused build
      cannot run on this GPU (e.g. no TMA descriptor support), the shard's top-k kernel becomes FUSED_FALLBACK and
      the error is recorded; a fused probe that runs and fails fails the calibration;
  (c) probe_graph_passb: the same test set for the CUDA-graph pass-B kernel graphcanon._fbg, launched exactly as the
      graph launches it (scale -1 read by negating the fp16 query, which is exact), at every block width the shard
      uses. The graph pass is used only after a PASS here.
A failed probe sets fp["ok"] = False, and the index then answers with FAISS.
"""
import time

from . import fused_shard
from . import shape_probe

CUBLAS_ROWS_LAUNCHED = (1, 16, 32, 64, 128, 256, 512, 1024, None)     # None = BATCH
_ORIG = {}
_CACHE = {}


def probe_heights(mod, shard):
    """calib_probe.probe_shard at every launched height class; PASS over the heights >= mod.LOWP_ROWS_MIN"""
    from . import calib_probe as cp
    import torch
    key = (torch.cuda.get_device_name(shard.dev), shard.DP, getattr(shard, "prec", None),
           shard.__class__.__name__, CUBLAS_ROWS_LAUNCHED)
    if key in _CACHE:
        return dict(_CACHE[key], cached=True, seconds=0.0)
    saved_rows, saved_cache = cp.CUBLAS_ROWS, cp._CACHE
    cp.CUBLAS_ROWS, cp._CACHE = CUBLAS_ROWS_LAUNCHED, {}
    try:
        p = cp.probe_shard(shard)
    finally:
        cp.CUBLAS_ROWS, cp._CACHE = saved_rows, saved_cache
    rmin = int(getattr(mod, "LOWP_ROWS_MIN", 1))
    for c in p["cublas"]:
        c["launched"] = c["rows"] >= rmin
    launched = [c for c in p["cublas"] if c["launched"]]
    one = [c for c in p["cublas"] if c["rows"] == 1]
    p["PASS_raw"] = p["PASS"]
    p["PASS"] = bool(all(c["PASS"] for c in launched) and p["triton"]["PASS"])
    p["heights_probed"] = [c["rows"] for c in p["cublas"]]
    p["rows_min_launched"] = rmin
    p["one_row"] = ({"PASS": one[0]["PASS"], "F_eff": one[0]["F_eff"], "launched": False,
                     "note": "never launched: low-precision score GEMMs are padded to >= LOWP_ROWS_MIN rows"}
                    if one else None)
    _CACHE[key] = {k: v for k, v in p.items() if k not in ("seconds", "cached")}
    return p


_GCACHE = {}


def probe_graph_passb(mod, shard):
    """(c) accumulation probe of graphcanon._fbg at the shard's padded dimension and fused block widths"""
    import importlib
    import torch
    import triton
    from . import fused_probe_b as FPB
    from . import a1probe as A1
    gc = importlib.import_module(mod.__name__ + ".graphcanon")
    fk = mod._fk
    bns = tuple(sorted({mod.effective_block(shard.N, k, mod.FUSED_BN) for k in range(1, 129)}
                       & set(fk.FA_TMA_BY_BN), reverse=True))
    key = (torch.cuda.get_device_name(shard.dev), shard.DP, bns, gc.FB_WARPS, gc.FB_STAGES, gc.GR,
           torch.__version__, triton.__version__)
    if key in _GCACHE:
        return dict(_GCACHE[key], cached=True, seconds=0.0)
    t0 = time.perf_counter()

    class GProbe(FPB.BProbe):
        def fb_sparse(self, cfg, q, X, thr, scale, rows, blocks, BN):
            qq = q if scale == 1.0 else -q                 # exact: the accumulator of -q is minus that of q
            return gc.probe_fbg_call(qq.contiguous(), X, thr, rows, blocks, BN, X.shape[0])

    cells = []
    with torch.cuda.device(shard.dev):
        P = GProbe(str(shard.dev), fk=fk)
        T, ex = A1.build_tests(shard.DP, "fp16", 24)
        for BN in bns:
            v = P.fcell("fb_sparse", {"num_warps": gc.FB_WARPS, "num_stages": gc.FB_STAGES}, shard.DP, 256,
                        max(32768, (len(T) + 1) * 256), T, ex, False, BN)
            v["kernel"] = "graph_fbg"
            cells.append({k: v.get(k) for k in ("kernel", "PASS", "F_eff", "rounding_mode", "DP", "BN", "fail_reasons",
                                                "hopper_F25_model_bit_mismatches", "launches")})
    out = {"PASS": bool(cells) and all(c["PASS"] for c in cells), "cells": cells, "block_widths": list(bns),
           "seconds": time.perf_counter() - t0, "cached": False}
    _GCACHE[key] = {k: v for k, v in out.items() if k != "seconds"}
    return out


def install(mod):
    if mod in _ORIG:
        return
    orig = mod.calibrate
    _ORIG[mod] = orig

    def calibrate(shard, *a, **kw):
        t0 = time.perf_counter()
        p1 = probe_heights(mod, shard)
        p2 = None
        if mod.TOPK_KERNEL == "fused" and shard.prec in ("fp16", "bf16"):
            try:
                p2 = fused_shard.probe_fused_shard(mod, shard)
            except Exception as e:  # noqa: BLE001
                if mod._alloc_failure(e):
                    raise
                shard._fused_fail(e, "fused build probe")
                p2 = {"PASS": None, "ran": False, "error": repr(e)[:400], "fallback": mod.FUSED_FALLBACK,
                      "note": "fused kernels cannot run on this GPU; top-k kernel switched for this shard"}
        p3 = None
        if mod.TOPK_KERNEL == "fused" and shard.prec == "fp16" and getattr(shard, "Xlp", None) is not None \
                and (p2 is not None and p2.get("PASS")):
            try:
                p3 = probe_graph_passb(mod, shard)
            except Exception as e:  # noqa: BLE001
                if mod._alloc_failure(e):
                    raise
                p3 = {"PASS": False, "error": repr(e)[:400]}
        shard.graph_probe = p3                            # graphcanon reads it: no graph without a PASS here
        fp = orig(shard, *a, **kw)
        fp["asm1_probe"] = p1
        fp["fused_probe"] = p2
        fp["graph_passb_probe"] = p3
        fp["probe_addon"] = "anchork.calib"
        fp["probe_seconds"] = time.perf_counter() - t0 - fp.get("seconds", 0.0)
        if (not p1["PASS"]) or (p2 is not None and p2.get("PASS") is False):
            fp["ok"] = False
            fp["fail"] = "assumption1_probe"
        return fp
    mod.calibrate = calibrate
    mod.SHAPE_PROBE = shape_probe.shape_probe

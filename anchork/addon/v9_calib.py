"""Probe add-on for the v9 release candidate (code/experimental/v9rc/cand_v9/addon/v9_calib.py; = v8_calib.py of v8rc, unchanged probes;
outside the rc_hash rule like v6_calib.py; md5 in cand_v9/ADDON.md5). v9 adds (c): the Assumption-1 probe of the
canonical CUDA-graph pass-B kernel twinflat/graphcanon._fbg (fused_probe's crafted tests and readout, the kernel
launched exactly as the graph launches it; scale -1 read by negating the fp16 query, which is exact), at every block
width the shard uses; a FAIL fails the calibration like (b). Text of v8_calib follows.

    mod = <load cand_v8/twinflat>; v8_calib.install(mod)

= v6_calib (tpds_harden/fusedB/v6_calib.py: cuBLAS + Triton Assumption-1 probe of calib_probe.py, fused probe of
fused_probe_b.py, call-time GEMM-descriptor probe of v5_calib.shape_probe) with two v8 changes:
  (a) heights (fix 2): the cuBLAS probe covers every row class the package can launch up to 1024 rows
      (_rows_class: 16, 32, 64, 128, 256, 512, 1024) and BATCH, plus the raw one-row GEMM. v8 never launches a
      low-precision score GEMM with fewer than LOWP_ROWS_MIN (16) rows, so the one-row verdict is recorded
      (fp["asm1_probe"]["one_row"]) but does not fail the calibration; every launched height must pass. Row classes
      above 1024 other than BATCH are probed at first use by the call-time guard (SHAPE_GUARD = "probe").
  (b) fused probe (fix 3): an exception of the fused build probe (e.g. Triton's TMA descriptor on a GPU without TMA:
      "operation not supported") is caught; the shard's top-k kernel becomes mod.FUSED_FALLBACK ("triton", whose
      kernels ip_blockmax / ip_rowthr the Triton probe (a) covers) and fp["fused_probe"] records the error and the
      choice. A fused probe that RUNS and fails (PASS False) still fails the calibration (v6 rule).
"""
import os
import sys
import time

PAPER = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), *[".."] * 5))   # <paper>/code/experimental/tpds_bugfix/cand_v8/addon
for _p in (f"{PAPER}/code/experimental/tpds_harden/fusedB", f"{PAPER}/code/experimental/tpds_fused",
           f"{PAPER}/code/experimental/tpds_v5rc", f"{PAPER}/code/experimental/certstress"):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import v6_calib  # noqa: E402  (probe_fused_shard)
import v5_calib  # noqa: E402  (shape_probe)

CUBLAS_ROWS_V8 = (1, 16, 32, 64, 128, 256, 512, 1024, None)     # None = BATCH
_ORIG = {}
_CACHE = {}


def probe_heights(mod, shard):
    """calib_probe.probe_shard with the v8 height set; PASS over the launched heights (>= mod.LOWP_ROWS_MIN)"""
    import calib_probe as cp
    import torch
    key = (torch.cuda.get_device_name(shard.dev), shard.DP, getattr(shard, "prec", None),
           shard.__class__.__name__, CUBLAS_ROWS_V8)
    if key in _CACHE:
        return dict(_CACHE[key], cached=True, seconds=0.0)
    saved_rows, saved_cache = cp.CUBLAS_ROWS, cp._CACHE
    cp.CUBLAS_ROWS, cp._CACHE = CUBLAS_ROWS_V8, {}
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
    """(c) Assumption 1 for graphcanon._fbg on this shard's padded dimension, block widths of the fused path"""
    import importlib
    import torch
    import triton
    import fused_probe_b as FPB
    import a1probe as A1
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
                p2 = v6_calib.probe_fused_shard(mod, shard)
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
        fp["probe_addon"] = "v9_calib"
        fp["probe_seconds"] = time.perf_counter() - t0 - fp.get("seconds", 0.0)
        if (not p1["PASS"]) or (p2 is not None and p2.get("PASS") is False):
            fp["ok"] = False
            fp["fail"] = "assumption1_probe"
        return fp
    mod.calibrate = calibrate
    mod.SHAPE_PROBE = v5_calib.shape_probe
    me = (os.path.abspath(__file__), "install")
    if me not in list(mod.WORKER_INIT):
        mod.WORKER_INIT = list(mod.WORKER_INIT) + [me]

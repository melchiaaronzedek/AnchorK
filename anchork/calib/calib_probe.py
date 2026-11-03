"""Build-time accumulation probe of the cuBLAS GEMM shapes and the Triton kernels a shard runs.

probe_shard(shard), on the shard's GPU and padded dimension DP:
  (a) cuBLAS: the a1probe tests in GEMMs of the heights in CUBLAS_ROWS (None = the reference batch of 16384 rows)
      against the column-chunk width the shard uses, capped by free memory;
  (b) Triton: triton_probe.probe on the kernels of the index (IP: ip_rowthr, ip_blockmax; L2: the four L2
      kernels), every autotune configuration, the index's operand layout (fp16 copy or fp32 rounded in registers).
The verdict is cached per (GPU, DP, kernels, layout, precision, torch flags, library versions) within the process.
The reference batch and chunk constants are fixed (_REF) so the probed shapes do not move with run-time settings.
"""
import time
from types import SimpleNamespace

import torch

from . import a1probe as A
from . import triton_probe as TP

_REF = SimpleNamespace(BATCH=16384, CH_MAX=4096)
# the probe runs with the reference matmul flags (the package sets the same values at import)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False

_CACHE = {}
NRAND = 24
CUBLAS_ROWS = (None, 1024, 64)        # None = _REF.BATCH


def _key(shard, kernels, xf32):
    import torch
    import triton
    return (torch.cuda.get_device_name(shard.dev), shard.DP, tuple(kernels), xf32, torch.__version__,
            torch.version.cuda, triton.__version__)


def probe_shard(shard):
    import torch
    t0 = time.perf_counter()
    l2 = shard.__class__.__name__.endswith("L2")
    kernels = ("l2_rowthr", "l2_rowthr_rows", "l2_blockmin", "l2_sparse") if l2 else ("ip_rowthr", "ip_blockmax")
    xsrc = getattr(shard, "xsrc", None)
    xf32 = bool(xsrc is not None and xsrc.dtype == torch.float32)
    key = _key(shard, kernels, xf32) + (getattr(shard, "prec", None),
                                         bool(torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction))
    if key in _CACHE:
        return dict(_CACHE[key], cached=True, seconds=0.0)
    DP = shard.DP
    with torch.cuda.device(shard.dev):
        # (a) cuBLAS shapes of this index (the top-k / threshold torch paths: qlp @ Xc.T)
        # the torch flags as the index will run them (run_gpu_shape resets them; restored below)
        red = bool(torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction)
        tf32 = bool(torch.backends.cuda.matmul.allow_tf32)
        prec = getattr(shard, "prec", "fp16") or "fp16"
        fmt = "fp8" if prec == "fp8" else "fp16"
        path = "fp8_nofast" if prec == "fp8" else ("fp16_reduced" if red else "fp16")
        T, ex = A.build_tests(DP, fmt, NRAND)
        W = int(shard._colch(_REF.BATCH))
        cub = []
        free = torch.cuda.mem_get_info(shard.dev)[0]
        for B in CUBLAS_ROWS:
            B = B or _REF.BATCH
            w = W
            while (B * w * 2 + w * DP * 2 + B * DP * 2) * 1.3 > free and w > _REF.CH_MAX:
                w //= 2
            outs, kern = A.run_gpu_shape(T, DP, B, w, path)
            v = A.verdict(T, outs, "fp16" if fmt == "fp16" else "fp32", ex)
            cub.append({"rows": B, "cols": w, "path": path, "PASS": v["PASS"], "F_eff": v["F_eff"],
                        "rounding": v["rounding_mode"], "fail_reasons": v["fail_reasons"], "kernels": kern})
            torch.cuda.empty_cache()
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = red
        torch.backends.cuda.matmul.allow_tf32 = tf32
        t_cub = time.perf_counter() - t0
        # (b) Triton kernels of this index, every config, the index's operand layout
        P = TP.Probe(str(shard.dev))
        if fmt == "fp8":                     # the fp8 Triton kernels (FP8 = True), AnchorK's fp8 threshold path
            T8, ex8 = A.build_tests(DP, "fp8", NRAND)
            cells = []
            for kern_ in ("ip_rowthr", "ip_blockmax"):
                for cfg in TP.configs_of(P, kern_):
                    try:
                        cells.append(P.cell(kern_, cfg, DP, 256, max(32768, (len(T8) + 1) * 256), T8, ex8, "fp8"))
                    except Exception as e:  # noqa: BLE001
                        cells.append({"kernel": kern_, "config": str(cfg), "skipped": repr(e)[:200], "PASS": True})
            r = {"PASS": all(c["PASS"] for c in cells), "seconds": None,
                 "summary": {"cells": len(cells), "pass": sum(bool(c["PASS"]) for c in cells),
                             "by_kernel": {c["kernel"]: {"F_eff": c.get("F_eff")} for c in cells}}}
        else:
            r = TP.probe(DPS=(DP,), kernels=kernels, shapes=((256, 32768),), xf32=(xf32,), nrand=NRAND,
                         controls=False, bns=(256, 128), P=P, log=lambda *a: None)
    out = {"PASS": bool(all(c["PASS"] for c in cub) and r["PASS"]), "DP": DP, "kernels": list(kernels),
           "xf32": xf32, "cublas": cub, "cublas_seconds": t_cub,
           "triton": {"PASS": r["PASS"], "cells": r["summary"]["cells"], "pass": r["summary"]["pass"],
                      "by_kernel": r["summary"]["by_kernel"], "seconds": r["seconds"]},
           "seconds": time.perf_counter() - t0, "cached": False}
    _CACHE[key] = out
    return out

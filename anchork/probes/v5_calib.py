"""tpds_v5rc probe add-on for the v5 release candidate (code/experimental/tpds_v5rc/release_candidate/twinflat):

    mod = v5_common.load_v5(); v5_calib.install(mod)

  (a) build time: exactly the v4 add-on (code/experimental/tpds_fused/fused_calib.py): the cuBLAS shape probe and the
      release Triton kernels (calib_probe.probe_shard) and every fused pass-A / pass-B configuration (fused_probe) in
      front of calibrate();
  (b) call time (numerics fix 4): mod.SHAPE_PROBE = shape_probe. The package issues every cuBLAS low-precision score
      GEMM in canonical shapes and asks this hook for the Assumption-1 verdict of each GEMM descriptor the first time
      it appears (cache per process; SHAPE_GUARD = "probe"). The hook runs the a1probe test set (crafted ladder,
      rounding, reduction, lone and bound cases + 24 random cases; code/experimental/a1probe) through THE SAME torch
      call the search path issues -- same rows, columns, inner dimension, operand leading dimensions and the same
      output view (a slice of the score chunk the search is about to fill, so the output leading dimension is the
      search's too) -- and applies a1probe.verdict (F_eff >= 24, exact reductions and lone terms, no bound
      violation), the rule of the build-time probe.
  (c) process replica mode: registers itself in mod.WORKER_INIT so every worker process installs (a) and (b) too.
"""
import os
import sys
import time

# v21: probe modules are the copies in this directory (v21_startup/probes); the frozen twinflat package from code/
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fused_calib  # noqa: E402
import a1probe as A1  # noqa: E402

NRAND = 24
_TESTS = {}
STATS = {"probes": 0, "seconds": 0.0, "fail": 0}


def _tests(DP):
    if DP not in _TESTS:
        T, ex = A1.build_tests(DP, "fp16", NRAND)
        _TESTS[DP] = (T, ex)
    return _TESTS[DP]


def shape_probe(shard, key, run, A_shape, B_shape, out):
    """Assumption-1 verdict of one score-GEMM descriptor (see module docstring); out = the search's own output view"""
    import numpy as np
    import torch
    t0 = time.perf_counter()
    Mp, DP = A_shape
    W = B_shape[0]
    dt = out.dtype
    if dt != torch.float16:
        return {"PASS": False, "reason": f"{dt}: the call-time probe covers fp16 (the default precision) only"}
    T, ex = _tests(DP)
    dev = out.device
    g = torch.Generator(device=dev); g.manual_seed(1234)
    B = (torch.randn((W, DP), device=dev, generator=g, dtype=torch.float16) * (1.0 / DP ** 0.5)).contiguous()
    nT = len(T)
    outs = np.empty(nT)
    cols_all = np.unique(np.linspace(0, W - 1, min(W, max(nT, 2))).round().astype(int))
    ngemm = 0
    for c0 in range(0, nT, Mp):
        chunk = list(range(c0, min(nT, c0 + Mp)))
        Aq = (torch.randn((Mp, DP), device=dev, generator=g, dtype=torch.float16) * (1.0 / DP ** 0.5)).contiguous()
        rows = np.unique(np.linspace(0, Mp - 1, len(chunk)).round().astype(int))
        if len(rows) < len(chunk):
            rows = np.arange(len(chunk))
        cols = cols_all[np.linspace(0, len(cols_all) - 1, len(chunk)).round().astype(int)]
        if len(np.unique(cols)) < len(chunk):
            cols = np.arange(len(chunk)) % W
        ci = torch.as_tensor(cols, device=dev)
        saved = B[ci].clone()
        for j, ti in enumerate(chunk):
            Aq[rows[j]] = torch.as_tensor(T[ti][4], device=dev, dtype=torch.float32).to(dt)
            B[cols[j]] = torch.as_tensor(T[ti][5], device=dev, dtype=torch.float32).to(dt)
        run(Aq, B, out)
        ngemm += 1
        ri = torch.as_tensor(rows[:len(chunk)], device=dev)
        outs[chunk] = out[ri, ci].float().double().cpu().numpy()
        B[ci] = saved
    v = A1.verdict(T, outs, "fp16", ex)
    dt_s = time.perf_counter() - t0
    STATS["probes"] += 1; STATS["seconds"] += dt_s; STATS["fail"] += int(not v["PASS"])
    return {"PASS": bool(v["PASS"]), "F_eff": v["F_eff"], "rounding": v["rounding_mode"],
            "fail_reasons": v["fail_reasons"], "bound": v["bound"], "tests": nT, "gemms": ngemm,
            "rows": Mp, "cols": W, "DP": DP, "ld_out": int(out.stride(0)), "probe_s": dt_s,
            "subnormal": v.get("subnormal"),                   # v21: the subnormal cases (informational)
            "subfield": v.get("subfield"), "g3raw": v.get("g3raw")}   # anchork_v2_proof (G3a): informational


def install(mod):
    fused_calib.install(mod)
    mod.SHAPE_PROBE = shape_probe
    me = (os.path.abspath(__file__), "install")
    if me not in list(mod.WORKER_INIT):
        mod.WORKER_INIT = list(mod.WORKER_INIT) + [me]

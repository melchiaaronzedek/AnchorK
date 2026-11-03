"""Call-time accumulation probe of one cuBLAS score-GEMM descriptor (mod.SHAPE_PROBE, used with SHAPE_GUARD =
"probe").

The package issues every low-precision score GEMM in canonical shapes and asks this hook for a verdict the first
time a descriptor appears (cached per process). The hook runs the a1probe test set (crafted cases + 24 random cases)
through the same torch call the search issues: same rows, columns, inner dimension, operand leading dimensions and
the same output view, a slice of the score chunk the search is about to fill, so the output leading dimension is
the search's too. The verdict rule is a1probe.verdict, as at build time.
"""
import time

from . import a1probe as A1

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
            "rows": Mp, "cols": W, "DP": DP, "ld_out": int(out.stride(0)), "probe_s": dt_s}

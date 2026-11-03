"""Run-time test of the accumulation assumption (Assumption 1) for a half-precision GEMM on the running GPU.

The certificate assumes that the tensor-core accumulator keeps at least 24 fraction bits, reduces partial sums in
fp32 and passes lone products through exactly. Crafted test vectors measure this directly:
  ladder     F_eff, the fraction bits kept when a small product is aligned against a large one (needs >= 24);
  rounding   truncation (RZ) or round-to-nearest of the final fp32 conversion (recorded; both are covered);
  reduction  a small term between a large term and its cancellation must survive (fp32 partial sums);
  lone       one product with a wide significand, cancelled later, must come through exactly;
  bound      random fp16 / fp8 vectors; every output must satisfy the accumulation bound with F = 24,
             |out - sum p| <= (exp((d'-1) kappa) - 1) sum |p| + half an output ulp, kappa = (1+2^-23) 2^-24 + 2^-23.
Each test is one (query row, index column) pair placed inside a GEMM of the shape under test, so the kernel the
library selects for that shape computes it. verdict() turns the outputs into PASS / FAIL; emulate() is a CPU model
of a truncating accumulator used to cross-check the measured bits.
"""
import math
from fractions import Fraction

import numpy as np

KAPPA24 = (1 + 2.0 ** -23) * 2.0 ** -24 + 2.0 ** -23


def split_pow2(a):
    """2^a = 2^ceil(a/2) * 2^floor(a/2)"""
    return 2.0 ** math.ceil(a / 2), 2.0 ** math.floor(a / 2)


def crafted(DP, e):
    """list of (name, kind, param, sign, q (DP,), x (DP,)) with exactly representable power-of-two factors"""
    T = []

    def new():
        return np.zeros(DP), np.zeros(DP)

    def put(q, x, k, sgn, a):
        qa, xa = split_pow2(a)
        q[k] = sgn * qa; x[k] = xa

    for s in (1, -1):
        for f in range(10, 27):
            c = 1 if f <= 23 else 2 ** (f - 23)
            q, x = new(); put(q, x, 0, s, e)
            for j in range(1, c + 1):
                put(q, x, j, s, e - f)
            put(q, x, 16, -s, e)
            T.append((f"ladder_f{f}_{'p' if s > 0 else 'n'}", "ladder", f, s, q, x))
        for nm, cnt, f in (("r1.5", 3, 24), ("r1.75", 7, 25)):
            q, x = new(); put(q, x, 0, s, e)
            for j in range(1, cnt + 1):
                put(q, x, j, s, e - f)
            put(q, x, 16, -s, e)
            T.append((f"round_{nm}_{'p' if s > 0 else 'n'}", "round", nm, s, q, x))
        q, x = new(); put(q, x, 0, s, e); put(q, x, (DP // 32) * 16, s, e - 20); put(q, x, DP - 1, -s, e)
        T.append((f"reduction_mid_{'p' if s > 0 else 'n'}", "reduction", "mid", s, q, x))
        q, x = new(); put(q, x, 0, s, e)
        for g in range(1, DP // 16 - 1):
            put(q, x, g * 16 + (g % 16), s, e - 22)
        put(q, x, DP - 1, -s, e)
        T.append((f"reduction_spread_{'p' if s > 0 else 'n'}", "reduction", "spread", s, q, x))
    return T


def lone_tests(DP, dtype):
    """single nonzero product with a wide significand, cancelled exactly by a later product"""
    T = []
    if dtype == "fp16":
        v = 1 + 2.0 ** -10                       # (1+2^-10)^2 = 1 + 2^-9 + 2^-20
        q, x = np.zeros(DP), np.zeros(DP)
        q[3] = v; x[3] = v; q[DP - 5] = -(1 + 2.0 ** -9); x[DP - 5] = 1.0
        T.append(("lone_p", "lone", None, 1, q, x))
        q2, x2 = -q, x.copy()
        T.append(("lone_n", "lone", None, -1, q2, x2))
    else:                                         # e4m3: (1+2^-3)^2 = 1 + 2^-2 + 2^-6
        v = 1 + 2.0 ** -3
        q, x = np.zeros(DP), np.zeros(DP)
        q[3] = v; x[3] = v; q[DP - 5] = -(1 + 2.0 ** -2); x[DP - 5] = 1.0
        T.append(("lone_p", "lone", None, 1, q, x))
    return T


def random_tests(DP, n, dtype, seed=0):
    rng = np.random.default_rng(seed + DP)
    T = []
    for i in range(n):
        if dtype == "fp16":
            ex = rng.integers(-10, -1, size=(2, DP)).astype(float)
            m = 1 + rng.integers(0, 1024, size=(2, DP)) / 1024.0
            v = np.where(rng.random((2, DP)) < 0.5, -1, 1) * m * 2.0 ** ex
            v = v.astype(np.float16).astype(np.float64)
        else:
            ex = rng.integers(-6, 1, size=(2, DP)).astype(float)
            m = 1 + rng.integers(0, 8, size=(2, DP)) / 8.0
            v = np.where(rng.random((2, DP)) < 0.5, -1, 1) * m * 2.0 ** ex
        if i % 4 == 1:                     # heavy cancellation: second half cancels most of the first half
            h = DP // 2
            v[0, h:2 * h] = -v[0, :h]; v[1, h:2 * h] = v[1, :h]
            v[0, 2 * h - 1] *= 2.0 ** -3 if dtype == "fp16" else 0.5
        if i % 4 == 2:                     # a few large products among many small ones
            big = rng.choice(DP, 3, replace=False)
            v[0, big] *= 2.0 ** (8 if dtype == "fp16" else 3)
        T.append((f"rand_{i}", "bound", i, 1, v[0], v[1]))
    return T


def exact_sum(q, x):
    s = Fraction(0); a = Fraction(0); nz = 0
    for qi, xi in zip(q.tolist(), x.tolist()):
        if qi != 0 and xi != 0:
            p = Fraction(qi) * Fraction(xi)
            s += p; a += abs(p); nz += 1
    return s, a, nz


def ulp_out(v, out):
    v = abs(v)
    if out == "fp16":
        return 2.0 ** (math.floor(math.log2(v)) - 10) if v >= 2.0 ** -14 else 2.0 ** -24
    return 2.0 ** (math.floor(math.log2(v)) - 23) if v >= 2.0 ** -126 else 2.0 ** -149


def _flog2(a):
    a = np.abs(a)
    return np.floor(np.log2(np.where(a > 0, a, 1.0)))


def _to32(s, mode):
    f = s.astype(np.float32)
    if mode == "RZ":
        over = np.abs(f.astype(np.float64)) > np.abs(s)
        f = np.where(over, np.nextafter(f, np.float32(0)), f)
    return f


def emulate(Qm, Xm, F=25, node=16, final="RZ", segments=1, seg_dtype=None, out="fp16"):
    """Qm, Xm: (T, DP) float64 operands (representable in the input format). k-chain of `node`-wide steps: the
    accumulator and the node's exact products are aligned to the largest exponent and truncated to F fraction bits
    (sign-magnitude), summed exactly and converted to fp32 (RZ or RN). segments > 1: the k range is split into that
    many contiguous ranges of whole steps, each chained from 0, the partials rounded to seg_dtype (e.g. fp16) and
    summed in that format (reduced-precision split-K). Output rounded (RN) to `out`."""
    T, DP = Qm.shape
    steps = list(range(0, DP, node))
    bounds = np.array_split(np.arange(len(steps)), segments)
    parts = []
    for seg in bounds:
        acc = np.zeros(T, np.float32)
        for si in seg:
            k0 = steps[si]
            p = Qm[:, k0:k0 + node] * Xm[:, k0:k0 + node]
            pe = np.where(p != 0, _flog2(Qm[:, k0:k0 + node]) + _flog2(Xm[:, k0:k0 + node]), -np.inf)
            ce = np.where(acc != 0, _flog2(acc.astype(np.float64)), -np.inf)
            emax = np.maximum(pe.max(1), ce)
            emax = np.where(np.isfinite(emax), emax, 0)
            ulp = np.exp2(emax - F)[:, None]
            terms = np.concatenate([acc.astype(np.float64)[:, None], p], 1)
            t = np.trunc(terms / ulp) * ulp
            acc = _to32(t.sum(1), final)
        parts.append(acc)
    if segments == 1:
        res = parts[0]
    else:
        dt = np.float16 if seg_dtype == "fp16" else np.float32
        res = parts[0].astype(dt)
        for p_ in parts[1:]:
            res = (res.astype(np.float64) + p_.astype(dt).astype(np.float64)).astype(dt)
        res = res.astype(np.float32)
    return res.astype(np.float16).astype(np.float64) if out == "fp16" else res.astype(np.float64)


def verdict(tests, outs, out_fmt, exact):
    """tests: list of test tuples; outs: observed outputs (float64); exact: list of (sum, sum|p|, nz)"""
    rec = {"tests": len(tests)}
    lad = {}
    for t, o, (s, a, nz) in zip(tests, outs, exact):
        if t[1] == "ladder":
            lad.setdefault(t[2], []).append(bool(o == float(s)))
    feff = None
    for f in sorted(lad):
        if all(lad[f]):
            feff = f
        else:
            break
    rec["F_eff"] = feff
    rec["ladder_kept"] = {str(f): all(v) for f, v in sorted(lad.items())}
    rnd = {}
    for t, o, (s, a, nz) in zip(tests, outs, exact):
        if t[1] == "round":
            # in units of ulp32 at 2^e (the e-23 power): read from the exact sum c 2^(e-f)
            u = float(s) / (1.5 if t[2] == "r1.5" else 1.75)
            ratio = o / u if u != 0 else float("nan")
            rnd[t[0]] = "RZ" if ratio == 1 else "RN" if ratio == 2 else ("lost" if o == 0 else f"other({ratio})")
    rec["rounding"] = rnd
    modes = set(rnd.values())
    rec["rounding_mode"] = modes.pop() if len(modes) == 1 else "mixed:" + ",".join(sorted(set(rnd.values())))
    red = {t[0]: bool(o == float(s)) for t, o, (s, a, nz) in zip(tests, outs, exact) if t[1] == "reduction"}
    rec["reduction_exact"] = red
    lone = {t[0]: bool(o == float(s)) for t, o, (s, a, nz) in zip(tests, outs, exact) if t[1] == "lone"}
    rec["lone_exact"] = lone
    worst, nviol, nb = 0.0, 0, 0
    for t, o, (s, a, nz) in zip(tests, outs, exact):
        if t[1] != "bound":
            continue
        nb += 1
        acc_b = math.expm1(max(nz - 1, 0) * KAPPA24) * float(a)
        allow = acc_b + 0.5 * ulp_out(abs(float(s)) + acc_b + 1e-300, out_fmt)
        err = abs(o - float(s)) if np.isfinite(o) else float("inf")
        worst = max(worst, err / allow)
        nviol += err > allow
    rec["bound"] = {"cases": nb, "violations": int(nviol), "max_err_over_allowed": worst}
    rec["PASS"] = bool(feff is not None and feff >= 24 and all(red.values()) and all(lone.values()) and nviol == 0)
    rec["fail_reasons"] = [r for r, bad in (("F_eff<24", not (feff is not None and feff >= 24)),
                                            ("reduction", not all(red.values())), ("lone", not all(lone.values())),
                                            ("bound", nviol > 0)) if bad]
    return rec


def gemm_kernels(fn):
    import torch
    from torch.profiler import profile, ProfilerActivity
    fn(); torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as p:
        fn(); torch.cuda.synchronize()
    names = sorted({e.name for e in p.events() if e.device_type == torch.autograd.DeviceType.CUDA})
    return [n for n in names if any(t in n.lower() for t in ("gemm", "xmma", "gmma", "cutlass", "nvjet", "splitk",
                                                              "split_k", "reduce"))]


def run_gpu_shape(tests, DP, B, W, path, seed=0):
    """place each test at a distinct (row, col) of a B x W GEMM with inner dimension DP; returns outputs, kernels"""
    import torch
    dev = torch.device("cuda")
    g = torch.Generator(device=dev); g.manual_seed(seed)
    T = len(tests)
    outs = np.empty(T)
    kern = None
    dt = torch.float16                      # staging format (fp8 e4m3 values are exact in fp16; fp8 tensors cannot
    gemm_dt = torch.float16 if path in ("fp16", "fp16_reduced") else torch.float8_e4m3fn   # be indexed on CUDA)
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = (path == "fp16_reduced")
    torch.backends.cuda.matmul.allow_tf32 = False
    Xf = (torch.randn((W, DP), device=dev, generator=g) / DP ** 0.5)
    X = Xf.to(dt); del Xf
    cols_all = np.unique(np.linspace(0, W - 1, min(W, max(T, 2))).round().astype(int))
    for c0 in range(0, T, B):
        chunk = list(range(c0, min(T, c0 + B)))
        Qf = (torch.randn((B, DP), device=dev, generator=g) / DP ** 0.5)
        Q = Qf.to(dt); del Qf
        rows = np.unique(np.linspace(0, B - 1, len(chunk)).round().astype(int))
        if len(rows) < len(chunk):
            rows = np.arange(len(chunk))
        cols = cols_all[np.linspace(0, len(cols_all) - 1, len(chunk)).round().astype(int)]
        if len(np.unique(cols)) < len(chunk):
            cols = np.arange(len(chunk)) % W
        saved = X[torch.as_tensor(cols, device=dev)].clone()
        for j, ti in enumerate(chunk):
            Q[rows[j]] = torch.as_tensor(tests[ti][4], device=dev, dtype=torch.float32).to(dt)
            X[cols[j]] = torch.as_tensor(tests[ti][5], device=dev, dtype=torch.float32).to(dt)
        if path in ("fp16", "fp16_reduced"):
            fn = lambda: Q @ X.T                                           # noqa: E731  (AnchorK _Shard._score)
        else:
            Q8, X8 = Q.to(gemm_dt), X.to(gemm_dt)
            one = torch.ones((), device=dev, dtype=torch.float32)
            fast = path == "fp8_fast"
            fn = lambda: torch._scaled_mm(Q8, X8.t(), scale_a=one, scale_b=one, out_dtype=torch.float32,  # noqa: E731
                                          use_fast_accum=fast)
        if kern is None:
            kern = gemm_kernels(fn)
        S = fn()
        ri = torch.as_tensor(rows[:len(chunk)], device=dev); ci = torch.as_tensor(cols[:len(chunk)], device=dev)
        vals = S[ri, ci].float().double().cpu().numpy()
        outs[chunk] = vals
        del S, Q
        if path not in ("fp16", "fp16_reduced"):
            del Q8, X8
        X[torch.as_tensor(cols, device=dev)] = saved
    del X; torch.cuda.empty_cache()
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    return outs, kern


def build_tests(DP, fmt, nrand):
    e = 12 if fmt == "fp16" else 8
    T = crafted(DP, e) + lone_tests(DP, fmt) + random_tests(DP, nrand, fmt)
    ex = [exact_sum(t[4], t[5]) for t in T]
    return T, ex

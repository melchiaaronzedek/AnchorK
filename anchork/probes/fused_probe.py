"""Assumption 1 probe for the tpds_fused kernels (add-on; extends code/experimental/certstress/triton_probe.py, whose
crafted a1probe tests and verdict are reused unchanged).

Kernels (fused_kernels.py == release_candidate/twinflat/_fused.py):
  fa_blockmax  pass A: fused fp16 GEMM + per-tile block maximum (fp32 accumulator, no rounding before the max)
  fb_sparse    pass B: sparse re-computation of hit (row, block) pairs + per-row threshold, one global list
Every configuration of FA_CONFIGS / FB_CONFIGS is launched explicitly (so the verdict holds whichever one autotune
picks), at each padded dimension DP, for the fp16 index copy (XPAD / masked) and the fp32 index rounded in
registers (XF32), and for each block width BN the candidate can dispatch.

Reading the fp32 accumulator out of kernels that never write a score (as triton_probe.py): each crafted test gets its
own query row and index column, every other operand is zero.
  fa_blockmax: the test column is the only nonzero column of its block, so the block maximum is max(v, 0); with
    scale +1 and -1 (exact) the value v is recovered: v = o(+1) if o(+1) > 0 else -o(-1).
  fb_sparse: per-row thresholds, 32-step bisection over the ordered fp32 bit patterns on "is (row, col) emitted",
    signs by scale +1 / -1; zero background columns never pass a positive threshold.
Then a1probe.verdict: F_eff (fraction bits kept), rounding mode, fp32 reductions exact, lone products exact, and the
Lemma 1/2 bound on random cases. PASS needs F_eff >= 24, exact reductions and lone products, no bound violation.

  python fused_probe.py [--quick] [--big] [--out results/tpds_fused]
Callable: probe_fused(DPS, BNS, xf32, shapes, P=None) -> dict (used by fused_calib.py inside calibrate()).
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np

# v21: probe modules are the copies in this directory (v21_startup/probes); the frozen twinflat package from code/
HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)
sys.path.insert(0, HERE)
import a1probe as A  # noqa: E402
import triton_probe as TP  # noqa: E402


class FProbe(TP.Probe):
    def __init__(self, dev="cuda", fk=None):
        super().__init__(dev)
        if fk is None:
            import fused_kernels as fk
        self.fk = fk

    def fa_blockmax(self, cfg, q, X, scale, BN):
        torch, fk = self.torch, self.fk
        M, D = q.shape; N = X.shape[0]
        NB = math.ceil(N / BN)
        out = torch.empty((M, NB), dtype=torch.float32, device=self.dev)
        c = self._cfg(cfg)
        grid = (math.ceil(M / c["BM"]) * NB,)
        xf32 = X.dtype == torch.float32
        kmask = X.shape[1] < D
        xpad = (not xf32) and (not kmask) and X.shape[0] >= NB * BN
        ck = fk._fa_blockmax.fn[grid](q, X, out, M, N, NB, float(scale), X.stride(0), X.shape[1], D=D, BK=fk._bk(D),
                                      XF32=xf32, KMASK=kmask, SCALE1=float(scale) == 1.0, XPAD=xpad, BN=BN, **c)
        self._keep_asm(f"fa_blockmax|{D}|{X.dtype}|{BN}|{float(scale) == 1.0}|{cfg}", ck)
        return out

    def fa_tma(self, cfg, q, X, scale, BN):
        fk = self.fk
        out = fk.block_max_tma(q.contiguous(), X, X.shape[0], BN, cfg=cfg, scale=scale)
        self.asm.setdefault(f"fa_tma|{q.shape[1]}|{BN}|{cfg}", {"note": "TMA persistent kernel (asm not kept)"})
        return out

    def fb_sparse(self, cfg, q, X, thr, scale, rows, blocks, BN):
        torch, fk = self.torch, self.fk
        M, D = q.shape; N = X.shape[0]
        hr = torch.as_tensor(rows, device=self.dev, dtype=torch.long)
        hb = torch.as_tensor(blocks, device=self.dev, dtype=torch.long)
        PR, WJ, WS, WC = fk.work_items(hr, hb, M, fk.SPARSE_GR)
        self.cnt.zero_()
        c = self._cfg(cfg)
        xf32 = X.dtype == torch.float32
        ck = fk._fb_sparse.fn[(len(WS),)](q, X, thr, PR, WJ, WS, WC, self.R, self.C, self.cnt, N, TP.NT, float(scale),
                                          X.stride(0), X.shape[1], D=D, BK=fk._bk(D), XF32=xf32,
                                          KMASK=X.shape[1] < D, SCALE1=float(scale) == 1.0, BN=BN,
                                          GR=fk.SPARSE_GR, **c)
        self._keep_asm(f"fb_sparse|{D}|{X.dtype}|{BN}|{float(scale) == 1.0}|{cfg}", ck)
        n = int(self.cnt[0])
        assert 0 <= n <= TP.NT, n
        return self.R[:n].long() * N + self.C[:n].long()

    def read_fb(self, cfg, q, X, rows, cols, M, N, BN):
        torch = self.torch
        T = len(rows)
        keys = torch.as_tensor(rows * N + cols, device=self.dev)

        def hit(thr_vals, scale):
            thr = torch.full((M,), float("inf"), device=self.dev)
            thr[torch.as_tensor(rows, device=self.dev)] = torch.as_tensor(thr_vals, device=self.dev)
            got = self.fb_sparse(cfg, q, X, thr, scale, rows, cols // BN, BN)
            return torch.isin(keys, got).cpu().numpy()

        tiny = np.full(T, 2.0 ** -149, np.float32)
        out = np.zeros(T, np.float64)
        launches = 0
        for scale in (1.0, -1.0):
            pos = hit(tiny, scale); launches += 1
            lo = np.full(T, TP._f2key(np.float32(2.0 ** -149)), np.int64)
            hi = np.full(T, TP._f2key(np.float32(np.inf)), np.int64)
            while (hi - lo > 1).any():
                mid = (lo + hi) // 2
                h = hit(TP._key2f(mid), scale); launches += 1
                lo = np.where(h, mid, lo); hi = np.where(h, hi, mid)
            v = TP._key2f(lo).astype(np.float64) * scale
            out = np.where(pos, v, out)
        return out, launches

    def fcell(self, kernel, cfg, DP, M, N, tests, exact, xf32=False, BN=256):
        torch = self.torch
        q, X, rows, cols = self.operands(tests, DP, M, N, "fp16", xf32)
        t0 = time.perf_counter()
        if kernel in ("fa_blockmax", "fa_tma"):
            fn = self.fa_blockmax if kernel == "fa_blockmax" else self.fa_tma
            r = torch.as_tensor(rows, device=self.dev); b = torch.as_tensor(cols // BN, device=self.dev)
            o1 = fn(cfg, q, X, 1.0, BN)[r, b].double().cpu().numpy()
            o2 = fn(cfg, q, X, -1.0, BN)[r, b].double().cpu().numpy()
            assert ((o1 == 0) | (o2 == 0)).all()
            outs = np.where(o1 > 0, o1, -o2); launches = 2
        elif kernel == "fb_sparse":
            outs, launches = self.read_fb(cfg, q, X, rows, cols, M, N, BN)
        else:
            raise ValueError(kernel)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        v = A.verdict(tests, outs, "fp32", exact)
        Qm = np.stack([t[4] for t in tests]); Xm = np.stack([t[5] for t in tests])
        hop = A.emulate(Qm, Xm, F=25, out="fp32")
        v["hopper_F25_model_bit_mismatches"] = int((outs.astype(np.float32).view(np.uint32)
                                                    != hop.astype(np.float32).view(np.uint32)).sum())
        v.update(kernel=kernel, config=str(cfg), DP=DP, rows=M, cols=N, fmt="fp16", xf32=xf32, BN=BN,
                 launches=launches, seconds=dt)
        del q, X
        return v


def configs(P, kernel):
    return {"fa_blockmax": P.fk.FA_CONFIGS, "fb_sparse": P.fk.FB_CONFIGS, "fa_tma": P.fk.FA_TMA_CONFIGS}[kernel]


def probe_fused(DPS=(96, 128, 224, 512, 960, 1024, 4096), BNS=(256, 128, 64), xf32=(False, True),
                shapes=((256, 32768),), kernels=("fa_blockmax", "fb_sparse", "fa_tma"), nrand=24, P=None, log=print):
    t0 = time.perf_counter()
    P = P or FProbe()
    cells, skipped = [], []
    for DP in DPS:
        T, ex = A.build_tests(DP, "fp16", nrand)
        for kernel in kernels:
            for cfg in configs(P, kernel):
                for (M, N) in shapes:
                    for xf in (xf32 if kernel != "fa_tma" else (False,)):
                        for BN in (BNS if kernel != "fa_tma" else tuple(b for b in BNS if b in P.fk.FA_TMA_BY_BN)):
                            try:
                                v = P.fcell(kernel, cfg, DP, M, max(N, (len(T) + 1) * 256), T, ex, xf, BN)
                            except Exception as e:  # noqa: BLE001
                                if "OutOfResources" not in type(e).__name__:
                                    raise
                                skipped.append({"kernel": kernel, "config": str(cfg), "DP": DP, "xf32": xf, "BN": BN,
                                                "reason": str(e)[:200]})
                                log(f"{kernel} DP={DP} BN={BN} {str(cfg)[:60]} SKIPPED (does not fit)")
                                continue
                            cells.append(v)
                            log(f"{kernel:<12} DP={DP:<5} {M}x{v['cols']} xf32={int(xf)} BN={BN:<4} {str(cfg)[:58]:<58} "
                                f"{'PASS' if v['PASS'] else 'FAIL'} F_eff={v['F_eff']} round={v['rounding_mode']} "
                                f"bound={v['bound']['max_err_over_allowed']:.3g} "
                                f"F25model_mism={v['hopper_F25_model_bit_mismatches']} {v['seconds']:.2f}s")
    by = {}
    for c in cells:
        b = by.setdefault(c["kernel"], {"cells": 0, "pass": 0, "F_eff": set(), "rounding": set(), "max_bound_ratio": 0.0,
                                        "F25_model_mismatch_cells": 0, "DP": set(), "BN": set(), "configs": set()})
        b["cells"] += 1; b["pass"] += bool(c["PASS"]); b["F_eff"].add(c["F_eff"]); b["rounding"].add(c["rounding_mode"])
        b["max_bound_ratio"] = max(b["max_bound_ratio"], c["bound"]["max_err_over_allowed"])
        b["F25_model_mismatch_cells"] += c["hopper_F25_model_bit_mismatches"] > 0
        b["DP"].add(c["DP"]); b["BN"].add(c["BN"]); b["configs"].add(c["config"])
    for b in by.values():
        for k in ("F_eff", "rounding", "DP", "BN"):
            b[k] = sorted(b[k], key=str)
        b["configs"] = len(b["configs"])
    summ = {"by_kernel": by, "cells": len(cells), "pass": sum(bool(c["PASS"]) for c in cells),
            "skipped_configs_out_of_resources": len(skipped)}
    return {"PASS": bool(cells) and summ["pass"] == summ["cells"], "summary": summ, "skipped": skipped,
            "cells": cells, "asm": P.asm, "seconds": time.perf_counter() - t0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(os.getenv("ANCHORK_RESULTS", "results"), "tpds_fused"))
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--big", action="store_true", help="production-size shapes (16384 x 262144) at DP 128/512/1024")
    a = ap.parse_args()
    sys.path.append(os.path.join(os.environ["ANCHORK_WORKSPACE"], "code", "experimental", "tpds_fused"))          # ft_common (main() only)
    import ft_common as C
    env = A.environment()
    env.update(C.provenance())
    if a.quick:
        r = probe_fused(DPS=(96, 512), BNS=(256,))
    else:
        r = probe_fused()
        if a.big:
            rb = probe_fused(DPS=(128, 512, 1024), BNS=(256,), xf32=(False,), shapes=((16384, 262144),))
            r["big_shapes"] = {"PASS": rb["PASS"], "summary": rb["summary"], "cells": rb["cells"], "seconds": rb["seconds"]}
            r["PASS"] = r["PASS"] and rb["PASS"]
    r["environment"] = env
    name = "fused_probe_quick.json" if a.quick else "fused_probe.json"
    C.write_json(os.path.join(a.out, name), r)
    print(json.dumps(r["summary"], indent=1, default=str))
    print(f"PASS={r['PASS']} seconds={r['seconds']:.1f}")


if __name__ == "__main__":
    main()

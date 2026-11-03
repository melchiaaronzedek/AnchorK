"""Canonical mode as one CUDA graph per (query height, k) (TIE_ORDER = "canonical", inner product).

Same contract and certificate as canonical.CanonicalIP (see canonical.py); only the execution differs: every step
of a batch runs on the GPU with fixed shapes and bounded buffers, captured once into a CUDA graph and replayed, so a
call costs one host-to-device copy, one replay and one device-to-host copy instead of ~300 kernel launches and
~40 host syncs.

  1. quantize, per-row bound and margin m (bounds.combine, fp32-accumulator form, directed cut) -- as _Shard.search.
  2. pass A: the package's fused TMA kernel (_fused._fa_blockmax_tma, the configuration the shard uses: probed by the
     calibration add-on, calib/addon.py) -> block maxima MX (fp32 accumulators, BN-wide blocks).
  3. witness and cut: group maxima of G consecutive blocks (_fused._gmax; comparisons only), t = K-th largest group
     maximum (K distinct groups -> K distinct columns with score >= t: a valid tau for Theorem 2, <= the block-level
     tau, so this candidate set is a superset of the non-graph path's), cut = cut_down(t, 2m) (directed).
  4. work list (comparisons only, _work): every (32-row group, block) with a block maximum >= the row's cut;
     the list capacity is every possible pair, so it cannot overflow.
  5. pass B (_fbg below): the fp16 x fp16 -> fp32-accumulator recomputation of each listed block for its 32 rows,
     arithmetic identical to _fused._fb_sparse (same tl.dot k-loop, BK, operand layout); a persistent loop over the
     list; every hit (score >= cut) gets a per-row slot from a per-hit atomic row counter (no bulk reservation).
     This kernel is probed for Assumption 1 by the add-on like _fb_sparse.
  6. exact values (_rn32): fp64 sums of the exact fp32 products of each candidate, interval e = gamma_d(2^-53)
     ||q|| ||x_j|| (rounded outward), RN32 of both ends; equal -> certified RN32 value (RN32 is monotone), else the
     row is flagged.
  7. selection (_sel): K rounds of (largest value, smallest id among equal values) per row.
  Flags per row (any -> the row is recomputed by the non-graph CanonicalIP path, which escalates exactly or runs the
  brute force): 1 candidate slots overflow, 2 fewer than K candidates, 4 invalid candidate, 16 non-finite maximum,
  128 an RN32 interval holds an fp32 boundary. So the graph never returns a row it has not certified.
Guards against a stale capture: the graph reads the static query buffer, which every call overwrites first; the index
arrays are fixed for the life of the graph (the searcher is dropped on add/reset).
"""
import numpy as np
import torch
import triton
import triton.language as tl

from . import bounds as _bounds
from .core import norm64_up, cut_down

GR = 32                    # rows per work item (pass B)
K_MAX = 128                # larger k: the non-graph path
ROWS_MAX = 4096            # larger query heights: the non-graph path (launch costs are amortised there)
PROGRAMS_PER_SM = 4        # persistent pass-B programs per SM
FB_WARPS, FB_STAGES = 4, 3  # pass-B configuration (= _fused.FB_CONFIGS[0]); probed by the add-on


def cap_for(k):
    return 1024 if k <= 16 else 2048 if k <= 64 else 4096


@triton.jit
def _work(MX, THR, WQ, WB, WN, FL, M, NB, WCAP, QG: tl.constexpr, BC: tl.constexpr):
    g = tl.program_id(0)
    b = tl.program_id(1) * BC + tl.arange(0, BC)
    r = g * QG + tl.arange(0, QG)
    mask = (r[:, None] < M) & (b[None, :] < NB)
    v = tl.load(MX + r.to(tl.int64)[:, None] * NB + b[None, :], mask=mask, other=float("-inf"))
    t = tl.load(THR + r, mask=r < M, other=float("inf"))
    bad = ((v != v) | (v == float("inf"))) & mask
    badrow = tl.sum(bad.to(tl.int32), axis=1) > 0
    tl.atomic_or(FL + r, 16, mask=badrow & (r < M))
    hit = (v >= t[:, None]) & mask
    active = tl.sum(hit.to(tl.int32), axis=0) > 0
    count = tl.sum(active.to(tl.int32), axis=0)
    if count > 0:
        base = tl.atomic_add(WN, count, sem="relaxed")
        pos = base + tl.cumsum(active.to(tl.int32), axis=0) - 1
        valid = active & (pos < WCAP)
        tl.store(WQ + pos, g + tl.zeros((BC,), tl.int32), mask=valid)
        tl.store(WB + pos, b, mask=valid)


@triton.jit
def _fbg(Q, X, THR, WQ, WB, WN, C, CNT, M, N, CAP, WCAP, SX, NPROG: tl.constexpr, D: tl.constexpr, BK: tl.constexpr,
         BN: tl.constexpr, GR: tl.constexpr):
    """pass B over the work list (persistent): rows g GR .. g GR + GR - 1 against block b (dot loop as _fb_sparse)"""
    total = tl.minimum(tl.load(WN), WCAP)
    for w in range(tl.program_id(0), total, NPROG):
        g = tl.load(WQ + w)
        j = tl.load(WB + w)
        i = tl.arange(0, GR)
        rr = g * GR + i
        mrow = rr < M
        rn = j * BN + tl.arange(0, BN)
        acc = tl.zeros((GR, BN), dtype=tl.float32)
        for k0 in range(0, D, BK):
            rk = k0 + tl.arange(0, BK)
            a = tl.load(Q + rr.to(tl.int64)[:, None] * D + rk[None, :], mask=mrow[:, None], other=0.0)
            b = tl.load(X + rn.to(tl.int64)[None, :] * SX + rk[:, None], mask=rn[None, :] < N, other=0.0)
            acc = tl.dot(a, b, acc)
        th = tl.load(THR + rr, mask=mrow, other=float("inf"))
        hit = (acc >= th[:, None]) & mrow[:, None] & (rn[None, :] < N)
        pos = tl.atomic_add(CNT + rr[:, None] + tl.zeros((GR, BN), tl.int32), tl.full((GR, BN), 1, tl.int32),
                            mask=hit, sem="relaxed")
        ok = hit & (pos < CAP)
        tl.store(C + rr.to(tl.int64)[:, None] * CAP + pos, rn[None, :] + tl.zeros((GR, BN), tl.int32), mask=ok)


@triton.jit
def _nextup64(x):
    bits = x.to(tl.int64, bitcast=True)
    step = tl.where(x > 0, bits + 1, bits - 1)
    step = tl.where(x == 0, tl.full((), 1, tl.int64), step)
    return step.to(tl.float64, bitcast=True)


@triton.jit
def _nextdown64(x):
    bits = x.to(tl.int64, bitcast=True)
    step = tl.where(x > 0, bits - 1, bits + 1)
    step = tl.where(x == 0, tl.full((), -9223372036854775807, tl.int64), step)
    return step.to(tl.float64, bitcast=True)


@triton.jit
def _rn32(Q, X, C, CNT, QN, XN, V, FL, N, G64, D: tl.constexpr, CAP: tl.constexpr, CD: tl.constexpr,
          CS: tl.constexpr):
    r = tl.program_id(0)
    n = tl.minimum(tl.load(CNT + r), CAP)
    d = tl.arange(0, CD)
    q = tl.load(Q + r.to(tl.int64) * D + d, mask=d < D, other=0.0).to(tl.float64)
    qn = tl.load(QN + r)
    nbad = 0
    for a in range(0, n, CS):
        slot = a + tl.arange(0, CS)
        used = slot < n
        c = tl.load(C + r.to(tl.int64) * CAP + slot, mask=used, other=0)
        valid = used & (c >= 0) & (c < N)
        x = tl.load(X + c.to(tl.int64)[:, None] * D + d[None, :], mask=valid[:, None] & (d[None, :] < D),
                    other=0.0).to(tl.float64)
        s = tl.sum(x * q[None, :], axis=1)                 # exact products, fp64 sum (any order: bound below)
        e = G64 * qn * tl.load(XN + c, mask=valid, other=0.0)
        lo = _nextdown64(s - e).to(tl.float32)
        hi = _nextup64(s + e).to(tl.float32)
        und = used & ((lo != hi) | ~valid)
        nbad += tl.sum(und.to(tl.int32), axis=0)
        tl.store(V + r.to(tl.int64) * CAP + slot, lo + 0.0, mask=used)
    if nbad > 0:
        tl.atomic_or(FL + r, 128)


@triton.jit
def _sel(C, V, CNT, FL, DOUT, IOUT, CAP: tl.constexpr, CP: tl.constexpr, K: tl.constexpr):
    r = tl.program_id(0)
    slot = tl.arange(0, CP)
    n = tl.load(CNT + r)
    used = (slot < CAP) & (slot < n)
    c = tl.load(C + r.to(tl.int64) * CAP + slot, mask=used, other=2147483647)
    v = tl.load(V + r.to(tl.int64) * CAP + slot, mask=used, other=float("-inf"))
    fl = tl.load(FL + r)
    if n > CAP:
        fl = fl | 1
    if n < K:
        fl = fl | 2
    for j in tl.static_range(K):
        best = tl.max(v, axis=0)
        win = tl.min(tl.where(used & (v == best), c, 2147483647), axis=0)
        if win == 2147483647:
            fl = fl | 2
        tl.store(DOUT + r * K + j, best)
        tl.store(IOUT + r * K + j, win.to(tl.int64))
        gone = c == win
        used = used & ~gone
        v = tl.where(gone, float("-inf"), v)
    tl.store(FL + r, fl)


class GraphUnavailable(RuntimeError):
    pass


class GraphCanonIP:
    """one captured canonical batch of M query rows, k results, on shard sh of the module tf"""

    MODE = "canonical"

    def __init__(self, tf, sh, M, k, xn):
        if not (1 <= k <= K_MAX and 1 <= M <= ROWS_MAX):
            raise GraphUnavailable("shape outside the graph envelope")
        fk = tf._fk
        if sh._topk_kernel() != "fused" or sh.Xlp is None or sh.Xlp.dtype != torch.float16 or fk.FA_IMPL != "tma" \
                or fk.NSUB != 1:
            raise GraphUnavailable("needs the fused TMA pass A on the fp16 copy")
        if tf.PRECISION != "fp16" or tf.MARGIN is not None or tf.MARGIN_MULT < 1.0 or tf.BOUND != "aposteriori":
            raise GraphUnavailable("needs the default certified filter")
        self.tf, self.sh, self.M, self.k = tf, sh, M, k
        dev = sh.dev
        self.N, self.d, self.DP = sh.N, sh.d, sh.DP
        self.BN = tf.effective_block(sh.N, k, tf.FUSED_BN)
        if self.BN not in fk.FA_TMA_BY_BN:
            raise GraphUnavailable("block width without a TMA configuration")
        gp = getattr(sh, "graph_probe", None) or {}
        if not gp.get("PASS") or self.BN not in gp.get("block_widths", []):
            raise GraphUnavailable("pass-B graph kernel not probed (Assumption 1) at this block width")
        self.NB = triton.cdiv(self.N, self.BN)
        self.G = fk._group_for(self.NB, k)
        if self.G < 2:
            raise GraphUnavailable("too few blocks for group witnesses")
        self.NG = triton.cdiv(self.NB, self.G)
        self.cap = cap_for(k)
        self.WCAP = triton.cdiv(M, GR) * self.NB
        if self.WCAP >= (1 << 31):
            raise GraphUnavailable("work list too long")
        self.nsm = torch.cuda.get_device_properties(dev).multi_processor_count
        self.xn = xn
        self.g64 = _bounds.gamma(self.d, 2.0 ** -53) * (1 + 2.0 ** -50)
        self.Q32 = torch.zeros((M, self.d), dtype=torch.float32, device=dev)
        self.Q16 = torch.zeros((M, self.DP), dtype=torch.float16, device=dev)
        self.MX = torch.empty((M, self.NB), dtype=torch.float32, device=dev)
        self.GM = torch.empty((M, self.NG), dtype=torch.float32, device=dev)
        self.WQ = torch.empty(self.WCAP, dtype=torch.int32, device=dev)
        self.WB = torch.empty(self.WCAP, dtype=torch.int32, device=dev)
        self.WN = torch.zeros(1, dtype=torch.int32, device=dev)
        self.C = torch.empty((M, self.cap), dtype=torch.int32, device=dev)
        self.CNT = torch.zeros(M, dtype=torch.int32, device=dev)
        self.FL = torch.zeros(M, dtype=torch.int32, device=dev)
        self.V = torch.empty((M, self.cap), dtype=torch.float32, device=dev)
        self.D = torch.empty((M, k), dtype=torch.float32, device=dev)
        self.I = torch.empty((M, k), dtype=torch.int64, device=dev)
        self.hD = torch.empty((M, k), dtype=torch.float32, pin_memory=True)
        self.hI = torch.empty((M, k), dtype=torch.int64, pin_memory=True)
        self.hF = torch.empty(M, dtype=torch.int32, pin_memory=True)
        from triton.tools.experimental_descriptor import create_2d_tma_descriptor
        cfg = dict(fk.FA_TMA_CONFIGS[fk.tma_cfg_index(self.DP, self.BN)])
        self.cfg_record = dict(cfg)
        self.BM, self.BK = cfg.pop("BM"), cfg.pop("BK")
        self.tcfg = cfg
        self.qd = create_2d_tma_descriptor(self.Q16.data_ptr(), M, self.DP, self.BM, self.BK, 2)
        self.xd = create_2d_tma_descriptor(sh.Xlp.data_ptr(), sh.Xlp.shape[0], self.DP, self.BN, self.BK, 2)
        self.graph = None
        s = torch.cuda.Stream(device=dev)
        s.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(s):
            for _ in range(2):
                self._pipeline()
        torch.cuda.current_stream(dev).wait_stream(s)
        torch.cuda.synchronize(dev)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            self._pipeline()
        torch.cuda.synchronize(dev)
        self.graph = g

    def _pipeline(self):
        tf, fk, sh = self.tf, self.tf._fk, self.sh
        M, k = self.M, self.k
        self.CNT.zero_(); self.FL.zero_(); self.WN.zero_()
        if self.MODE == "reference":
            self.C.zero_()                                 # unused slots hold column 0 (re-scored, never selected)
        self.Q16[:, :self.d].copy_(self.Q32.to(torch.float16))
        qn = norm64_up(self.Q32)
        dq = norm64_up(self.Q16[:, :self.d].double() - self.Q32.double())
        bound = _bounds.combine(dq, qn, sh.dxmax, sh.xmax, self.d, "fp16", "fp32", cut="directed")
        m2 = 2 * tf.MARGIN_MULT * bound
        grid = (min(self.nsm, triton.cdiv(M, self.BM) * self.NB),)
        fk._fa_blockmax_tma[grid](self.qd, self.xd, self.MX, M, self.N, self.NB, 1.0, NUM_SMS=self.nsm, D=self.DP,
                                  BN=self.BN, BM=self.BM, BK=self.BK, DT=tl.float16, SCALE1=True, NS=1, EPI=1,
                                  OUT2=self.MX, DUAL=False, **self.tcfg)
        BC = max(fk.GMX_BC, self.G)
        fk._gmax[(triton.cdiv(M, fk.GMX_BR), triton.cdiv(self.NB, BC))](self.MX, self.GM, M, self.NB, self.NG,
                                                                      BR=fk.GMX_BR, BC=BC, G=self.G, num_warps=4)
        t = self.GM.amax(1) if k == 1 else torch.topk(self.GM, k, dim=1).values[:, -1]
        thr = cut_down(t, m2).contiguous()
        _work[(triton.cdiv(M, GR), triton.cdiv(self.NB, 128))](self.MX, thr, self.WQ, self.WB, self.WN, self.FL, M,
                                                              self.NB, self.WCAP, QG=GR, BC=128, num_warps=4)
        npg = self.nsm * PROGRAMS_PER_SM
        _fbg[(npg,)](self.Q16, sh.Xlp, thr, self.WQ, self.WB, self.WN, self.C, self.CNT, M, self.N, self.cap,
                     self.WCAP, sh.Xlp.stride(0), NPROG=npg, D=self.DP, BK=fk._bk(self.DP), BN=self.BN, GR=GR,
                     num_warps=FB_WARPS, num_stages=FB_STAGES)
        if self.MODE == "reference":
            self._post_ref()
            return
        _rn32[(M,)](self.Q32, sh.X32, self.C, self.CNT, qn, self.xn, self.V, self.FL, self.N, self.g64, D=self.d,
                    CAP=self.cap, CD=triton.next_power_of_2(self.d), CS=64, num_warps=4)
        _sel[(M,)](self.C, self.V, self.CNT, self.FL, self.D, self.I, CAP=self.cap,
                   CP=triton.next_power_of_2(self.cap), K=k, num_warps=4)

    def run(self, q):
        """q: (M x d) float32 numpy rows (finite, inside the fp16 filter's range: the caller checks). Returns
        (D, I, flagged row indices) as numpy; flagged rows must be recomputed by the caller."""
        self.Q32.copy_(torch.from_numpy(q))
        self.graph.replay()
        self.hD.copy_(self.D, non_blocking=True); self.hI.copy_(self.I, non_blocking=True)
        self.hF.copy_(self.FL, non_blocking=True)
        torch.cuda.current_stream(self.sh.dev).synchronize()
        return self.hD.numpy().copy(), self.hI.numpy().copy(), np.nonzero(self.hF.numpy())[0]

    def counts(self):
        return {"work_items": int(self.WN.item()), "cand_max": int(self.CNT.max().item()),
                "cand_total": int(self.CNT.sum().item())}


@triton.jit
def _selref(C, S, CNT, FL, DOUT, IOUT, TAIL, CAP: tl.constexpr, CP: tl.constexpr, K: tl.constexpr):
    """reference-byte pass 1 selection on FAISS-bit scores S: first K by (score desc, column asc) and the tie test of
    core.assemble (two equal scores among the first K + 1 positions -> flag 256); candidates in an unverified ragged
    tile (column >= TAIL) -> flag 512; overflow 1, too few 2"""
    r = tl.program_id(0)
    slot = tl.arange(0, CP)
    n = tl.load(CNT + r)
    used = (slot < CAP) & (slot < n)
    c = tl.load(C + r.to(tl.int64) * CAP + slot, mask=used, other=2147483647)
    v = tl.load(S + r.to(tl.int64) * CAP + slot, mask=used, other=float("-inf"))
    fl = tl.load(FL + r)
    if n > CAP:
        fl = fl | 1
    if n < K:
        fl = fl | 2
    if tl.sum((used & (c >= TAIL)).to(tl.int32), axis=0) > 0:
        fl = fl | 512
    prev = tl.full((), 0.0, tl.float32)
    for j in tl.static_range(K + 1):
        live = tl.sum(used.to(tl.int32), axis=0) > 0
        best = tl.max(tl.where(used, v, float("-inf")), axis=0)
        win = tl.min(tl.where(used & (v == best), c, 2147483647), axis=0)
        if j > 0:
            if live & (best == prev):
                fl = fl | 256
        if j < K:
            tl.store(DOUT + r * K + j, best)
            tl.store(IOUT + r * K + j, win.to(tl.int64))
        prev = best
        gone = used & (c == win)
        used = used & ~gone
    tl.store(FL + r, fl)


class GraphRefIP(GraphCanonIP):
    """AnchorK's reference-byte pass 1 as one CUDA graph (TIE_ORDER = "faiss"): the candidates of GraphCanonIP
    (a superset of the non-graph pass 1's: same certificate, group-level tau), re-scored with FAISS's bits by the
    calibrated sequential FMA chain (_triton.rescore_fma: the shard must have fma_ok, the same re-score the non-graph
    pass 1 uses then), the shard's zero-sign rule, then _selref. A row whose answer is fixed by its scores (no equal
    scores among the first K + 1, no candidate in an unverified ragged tile, no overflow) is FAISS's row (Theorem 1:
    identical routing to the non-graph pass 1, whose candidate set is contained in this one and contains every column
    whose exact score is >= the exact K-th); every other row goes to the caller's tie path (TDTR / FAISS)."""
    MODE = "reference"

    def __init__(self, tf, sh, M, k, xn=None):
        if not sh.fma_ok or tf.RESCORE not in ("auto", "fma"):
            raise GraphUnavailable("reference graph needs the calibrated FMA-chain re-score")
        self.Rflat = torch.arange(M, device=sh.dev, dtype=torch.int64).repeat_interleave(cap_for(k)).to(torch.int32)
        self.tail = sh.N if sh.col_tail_ok else sh.col_tail
        super().__init__(tf, sh, M, k, xn if xn is not None else torch.zeros(1, dtype=torch.float64, device=sh.dev))

    def _post_ref(self):
        tf, sh = self.tf, self.sh
        from . import _triton as _tk
        from .core import canon_zero
        S = _tk.rescore_fma(self.Q32, sh.X32, self.Rflat, self.C.view(-1))
        if sh.zero_canon:
            S = canon_zero(S)
        _selref[(self.M,)](self.C, S, self.CNT, self.FL, self.D, self.I, self.tail, CAP=self.cap,
                           CP=triton.next_power_of_2(self.cap), K=self.k, num_warps=4)


# ── probe hook: pass B (_fbg) through the add-on's Assumption-1 readout ────────────────────────────────────────────
def probe_fbg_call(q, X, thr, rows, blocks, BN, N, cap=4096):
    """emitted (row * N + col) keys of _fbg for the (row, block) hit pairs given (the probe's interface; threshold per
    row, +inf elsewhere). Work items are the distinct (row // GR, block) pairs, as in the graph."""
    dev = q.device
    M, D = q.shape
    items = torch.unique(torch.as_tensor(rows, device=dev, dtype=torch.long) // GR * (1 << 32)
                         + torch.as_tensor(blocks, device=dev, dtype=torch.long))
    WQ = (items >> 32).to(torch.int32).contiguous(); WB = (items & 0xFFFFFFFF).to(torch.int32).contiguous()
    WN = torch.tensor([len(items)], dtype=torch.int32, device=dev)
    C = torch.empty((M, cap), dtype=torch.int32, device=dev)
    CNT = torch.zeros(M, dtype=torch.int32, device=dev)
    nsm = torch.cuda.get_device_properties(dev).multi_processor_count
    npg = nsm * PROGRAMS_PER_SM
    from . import _fused as fk
    _fbg[(npg,)](q, X, thr, WQ, WB, WN, C, CNT, M, N, cap, len(items), X.stride(0), NPROG=npg, D=D, BK=fk._bk(D),
                 BN=BN, GR=GR, num_warps=FB_WARPS, num_stages=FB_STAGES)
    n = CNT.clamp(max=cap)
    assert int(CNT.max()) <= cap
    r = torch.repeat_interleave(torch.arange(M, device=dev), n.long())
    off = torch.arange(int(n.sum()), device=dev) - torch.repeat_interleave(torch.cumsum(n, 0) - n, n.long())
    c = C[r, off].long()
    return r * N + c

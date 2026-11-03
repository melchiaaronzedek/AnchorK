"""AnchorK for squared L2: a drop-in for faiss.IndexFlatL2 + index_cpu_to_all_gpus that returns FAISS 1.8.0
GpuIndexFlatL2's (D, I) bit for bit, including the order of equal distances.

FAISS's arithmetic (docs/NOTES_L2.md, l2arith.py): s = the sequential fp32 FMA chain, g = fl(Xn + fl(-2 s)) is what
the k-select compares (smallest first), D = max(0, fl(g + Qn)) is returned; with several 262,144-column tiles the D of
each tile's k best are merged. Per batch of query rows:
  1. fp16 tensor-core dots v and g^ = fl(Xn + (-2) v), with per-row bounds E_g >= |g^ - g| and
     E_D >= |D - max(0, g^ + Qn)| (bounds.l2_terms).
  2. Block-min certificate: tau = k-th smallest block minimum of g^, T = max(0, tau + Qn). Then D_k <= T + E_D, so
     every item with D <= D_k has g^ <= T + 2 E_D - Qn; those are kept (fused Triton GEMM + filter).
  3. Exact re-scoring of the kept pairs with FAISS's bits.
  4. Tie determinacy: one tile selects by g, several tiles merge by D; a row is fixed when the k + 1 smallest keys are
     distinct (k = 1 is always resolved, see _k1_multitile). Other rows go to FAISS or to TieEmu-L2
     (tieemu/tieemu_l2.py: FAISS's own BlockSelect, Dir = false, on certified keys).
Outside the checked envelope (index < MIN_COLS rows, k > MAX_K, |entries| > 6e4, non-finite values, failed
calibration, not enough memory, THRESHOLD set) the search is done by FAISS.
"""
import os
import sys
import time

import numpy as np
import torch

import faiss as _faiss

from . import bounds as _bounds
from . import l2arith as _arith
from .core import effective_block, sortable_desc

_tf = sys.modules[__package__]          # the anchork package: settings are read from it at call time
# L2-only setting (lives on the package like the others): candidate filter output. "rows" (default): a counter and
# slots per query row; True / False: one shared list with one atomic per output tile (+ in-tile prefix sum) / per hit
if not hasattr(_tf, "L2_TILE_ATOMIC"):
    _tf.L2_TILE_ATOMIC = "rows"
# second pass of the threshold filter: "sparse" (re-score only the (row, block) pairs whose block minimum passes the
# cut; work items of SPARSE_GR rows x BN columns) or "dense" (fused GEMM + filter over the whole index again)
if not hasattr(_tf, "L2_FILTER"):
    _tf.L2_FILTER = "sparse"


try:
    from .l2_triton import block_min, _RowThrL2, sparse_pairs
except Exception as _e:  # noqa: BLE001  (no GPU driver: L2 searches go to FAISS)
    block_min = _RowThrL2 = sparse_pairs = None


def f32_up(x64):
    """the smallest float32 >= x64 (float64 tensor)"""
    t = x64.float()
    return torch.where(t.double() < x64, torch.nextafter(t, torch.full_like(t, float("inf"))), t)


# ── ordering and FAISS's answer from exact candidates ───────────────────────────────────────────────────────────
def _order_asc(r, c, key):
    """permutation sorting pairs by (row asc, key asc, column asc); -0.0 == +0.0"""
    if len(r) == 0:
        return torch.zeros(0, dtype=torch.long, device=r.device)
    o = torch.argsort(c, stable=True)
    kk = (r[o].to(torch.int64) << 32) | sortable_desc(-(key[o] + 0.0))
    return o[torch.argsort(kk, stable=True)]


def _k1_multitile(r, c, g, D, B, TC):
    """FAISS's k = 1 answer with several column tiles: per tile l2SelectMin1 (lexicographic minimum of (g, column)),
    then blockSelectPair<1, 1, 128 threads> over the clamped D of the tiles: thread t % 128 keeps the first of its
    equal minima (tiles t, t + 128, ...), each warp the lexicographic (D, index) minimum of its lanes, and thread 0
    the first warp (0..3) holding the minimum. Exact when every tile whose minimum equals the row minimum has that
    minimum among the candidates (true for AnchorK's candidate set). Returns (D, I) of shape (B,)."""
    dev = r.device
    t = c // TC
    # per (row, tile): lexicographic minimum of (g, column)
    o = torch.argsort(c, stable=True)
    o = o[torch.argsort(sortable_desc(-(g[o] + 0.0)), stable=True)]
    o = o[torch.argsort((r[o] << 20) | t[o], stable=True)]
    r, c, g, D, t = r[o], c[o], g[o], D[o], t[o]
    first = torch.ones(len(r), dtype=torch.bool, device=dev)
    first[1:] = (r[1:] != r[:-1]) | (t[1:] != t[:-1])
    r, c, D, t = r[first], c[first], D[first], t[first]
    Dmin = torch.full((B,), float("inf"), dtype=torch.float32, device=dev)
    Dmin.scatter_reduce_(0, r, D, reduce="amin")
    tied = D == Dmin[r]
    r, c, D, t = r[tied], c[tied], D[tied], t[tied]
    th = t % 128
    w = th // 32
    # per (row, thread): the first tile (smallest t)
    o = torch.argsort(t, stable=True)
    o = o[torch.argsort((r[o] << 8) | th[o], stable=True)]
    r, c, D, t, th, w = r[o], c[o], D[o], t[o], th[o], w[o]
    first = torch.ones(len(r), dtype=torch.bool, device=dev)
    first[1:] = (r[1:] != r[:-1]) | (th[1:] != th[:-1])
    r, c, D, w = r[first], c[first], D[first], w[first]
    # per row: the smallest warp holding the minimum, then the smallest index inside it
    o = torch.argsort(c, stable=True)
    o = o[torch.argsort((r[o] << 4) | w[o], stable=True)]
    r, c, D = r[o], c[o], D[o]
    first = torch.ones(len(r), dtype=torch.bool, device=dev)
    first[1:] = r[1:] != r[:-1]
    Do = torch.full((B,), float("inf"), dtype=torch.float32, device=dev)
    Io = torch.full((B,), -1, dtype=torch.int64, device=dev)
    Do[r[first]] = D[first]; Io[r[first]] = c[first]
    return Do, Io


def assemble_l2(r, c, g, D, B, k, n_tiles, TC):
    """FAISS's (D, I) from exact candidates (any order), and amb: rows whose answer depends on FAISS's internal tie
    order. One tile: selection by g; several tiles: merge by D."""
    dev = r.device
    Do = torch.full((B, k), float("inf"), dtype=torch.float32, device=dev)
    Io = torch.full((B, k), -1, dtype=torch.long, device=dev)
    amb = torch.zeros(B, dtype=torch.bool, device=dev)
    if len(r) == 0:
        return Do, Io, amb
    key = g if n_tiles == 1 else D
    o = _order_asc(r, c, key)
    r, c, g, D, key = r[o], c[o], g[o], D[o], key[o]
    first = torch.searchsorted(r, torch.arange(B, device=dev, dtype=r.dtype))
    rank = torch.arange(len(r), device=dev) - first[r]
    kk = rank < k
    Do[r[kk], rank[kk]] = D[kk]
    Io[r[kk], rank[kk]] = c[kk]
    if k == 1 and n_tiles > 1:
        tie = torch.zeros(B, dtype=torch.bool, device=dev)
        if len(r) > 1:
            e = (r[1:] == r[:-1]) & (key[1:] == key[:-1]) & (rank[1:] == 1)
            tie[r[1:][e]] = True
        rows = torch.nonzero(tie).flatten()
        if len(rows):
            sel = tie[r]
            Dk, Ik = _k1_multitile(r[sel], c[sel], g[sel], D[sel], B, TC)
            Do[rows, 0] = Dk[rows]; Io[rows, 0] = Ik[rows]
        return Do, Io, amb
    if k > 1 and len(r) > 1:
        eq = (r[1:] == r[:-1]) & (key[1:] == key[:-1]) & (rank[1:] <= k)
        amb[r[1:][eq]] = True
    return Do, Io, amb


# ── shard ──────────────────────────────────────────────────────────────────────────────────────────────────────
def _load_tieemu_l2():
    try:
        import importlib.util
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tieemu", "tieemu_l2.py")
        spec = importlib.util.spec_from_file_location("anchork_tieemu_l2_mod", path)
        mod = importlib.util.module_from_spec(spec)
        mod.ANCHORK_PKG = __package__              # its submodules (e.g. _triton) are loaded from this package
        spec.loader.exec_module(mod)
        from ._tlock import serialise as _serialise
        _serialise(vars(mod))                       # its autotuned kernel runs under the launch lock (_tlock.py)
        mod.lib()
        return mod
    except Exception as e:  # noqa: BLE001
        _tf._log(f"TieEmu-L2 unavailable ({e}); delegated rows use FAISS")
        return None


_TIEEMU_L2 = None


_TIEEMU_L2_PAIR = []


def _load_tieemu_l2_cached():
    """TieEmu-L2's module, loaded once, for its library (the L2 pair pass)"""
    if not _TIEEMU_L2_PAIR:
        _TIEEMU_L2_PAIR.append(_load_tieemu_l2())
    return _TIEEMU_L2_PAIR[0]


class _ShardL2(_tf._Shard):
    """one full copy of the index on one GPU, squared L2"""

    def __init__(self, dev, X):
        super().__init__(dev, X)
        with torch.cuda.device(self.dev):
            self.xnF = _arith.faiss_sqnorms(self.X32) if self.N else torch.zeros(0, device=self.dev)
            self.finite = self.finite and bool(torch.isfinite(self.xnF).all())
            self.thr_l2 = _RowThrL2(self.dev) if _RowThrL2 is not None else None
            self.n_tiles = -(-self.N // self.tile_cols) if self.N else 0

    def build_faiss_index(self, X):
        with torch.cuda.device(self.dev):
            cfg = _faiss.GpuIndexFlatConfig(); cfg.device = self.devno
            self.fidx = _faiss.GpuIndexFlatL2(self.res, self.d, cfg)
            self.fidx.add(X)

    def _bfknn(self, qt, k, ncols=None, col0=0):
        """FAISS L2 bfKnn of qt against index rows [col0, col0 + ncols) (default: the whole index);
        returned ids are relative to col0"""
        m = len(qt)
        nv = self.N - col0 if ncols is None else int(ncols)
        Dt = torch.empty((m, k), dtype=torch.float32, device=self.dev)
        It = torch.empty((m, k), dtype=torch.int64, device=self.dev)
        a = _faiss.GpuDistanceParams()
        a.metric = _faiss.METRIC_L2; a.k = k; a.dims = self.d
        a.vectors = _faiss.cast_integer_to_void_ptr(self.X32[col0:].data_ptr()); a.vectorsRowMajor = True
        a.vectorType = _faiss.DistanceDataType_F32; a.numVectors = nv
        a.queries = _faiss.cast_integer_to_void_ptr(qt.data_ptr()); a.queriesRowMajor = True
        a.queryType = _faiss.DistanceDataType_F32; a.numQueries = m
        a.outDistances = _faiss.cast_integer_to_float_ptr(Dt.data_ptr())
        a.outIndicesType = _faiss.IndicesDataType_I64
        a.outIndices = _faiss.cast_integer_to_void_ptr(It.data_ptr())
        a.device = self.devno
        torch.cuda.synchronize(self.dev)
        try:
            _faiss.bfKnn(self.res, a)
        except RuntimeError:
            torch.cuda.empty_cache()
            _faiss.bfKnn(self.res, a)
        torch.cuda.synchronize(self.dev)
        return Dt, It

    # column-tile route of faiss_rows (used when FAISS runs out of memory): the L2 pair pass
    def _tiles_lib_ok(self):
        return _TIEEMU_L2 is not None or _load_tieemu_l2_cached() is not None

    def _pair_tiles(self, OK, OV, k, nT, qb):
        """FAISS's incrementIndex + BlockSelectPair (Dir = false) over per-tile D lists (libtieemu_l2, verbatim FAISS
        1.8.0 headers; the same calls TieEmu-L2 makes after its tiles)"""
        import ctypes
        L = (_TIEEMU_L2 or _load_tieemu_l2_cached()).lib()
        m = len(OK)
        Db = torch.empty((m, k), dtype=torch.float32, device=self.dev)
        Ib = torch.empty((m, k), dtype=torch.int64, device=self.dev)
        stream = ctypes.c_void_p(torch.cuda.current_stream(self.dev).cuda_stream)
        p = lambda t: ctypes.c_void_p(t.data_ptr())  # noqa: E731
        rc = L.tie2_increment(p(OV), m, nT * k, k, self.tile_cols, stream)
        if rc != 0:
            raise RuntimeError(f"tie2_increment: CUDA error {rc}")
        rc = L.tie2_pair(p(OK), p(OV), nT * k, nT * k, p(Db), p(Ib), k, k, m, stream)
        if rc != 0:
            raise RuntimeError(f"tie2_pair: CUDA error {rc}")
        return Db, Ib

    def ip_scores(self, q32, r, c, mode=None):
        return super().exact_scores(q32, r, c, mode)

    def exact_scores(self, q32, r, c, mode=None):
        """FAISS's D bits of pairs (r, c), r sorted ascending (used by calibrate / height_ok)"""
        s = self.ip_scores(q32, r, c, mode)
        qn = _arith.faiss_sqnorms(q32.contiguous())
        return _arith.combine(s, self.xnF[c], qn[r])[1]

    def warm_kernels(self):
        if not _tf._HAVE_TRITON:
            return
        with torch.cuda.device(self.dev):
            q = torch.zeros((_tf.BATCH, self.DP), dtype=torch.float16, device=self.dev)
            ninf = torch.full((_tf.BATCH,), float("-inf"), device=self.dev)
            self.thr_l2(q, self.xsrc, self.xnF, self.N, ninf)
            for bn in (256, 128):
                block_min(q, self.xsrc, self.xnF, self.N, bn)
            torch.cuda.synchronize(self.dev)

    def search(self, q, k, thr, st, want_pairs=False):
        if thr is not None or want_pairs:
            raise NotImplementedError("AnchorK L2: threshold / range search is not implemented")
        T = _tf
        self.build_lowp("fp16")
        clock = T._Clock(self.dev, st)
        B = len(q)
        q32 = torch.from_numpy(q).to(self.dev, non_blocking=True)
        qn = q32.double().norm(dim=1) * T.UP64                       # fp64, rounded up
        qnF = _arith.faiss_sqnorms(q32)
        bad = ~torch.isfinite(qn) | ~torch.isfinite(qnF) | (q32.abs().amax(dim=1) > 6.0e4) | \
            ((qn + self.xmax) ** 2 > 1e37)
        if bool(bad.any()):
            q32 = q32.clone(); q32[bad] = 0
            qn = torch.where(bad, torch.zeros_like(qn), qn); qnF = torch.where(bad, torch.zeros_like(qnF), qnF)
        self._bad_np = torch.nonzero(bad).flatten().cpu().numpy() if bool(bad.any()) else None   # per-path counters
        self._last_mode = "pass1"
        clock("h2d")
        q16 = torch.zeros((B, self.DP), dtype=torch.float16, device=self.dev)
        q16[:, :self.d] = q32.half()
        dq = (q16[:, :self.d].double() - q32.double()).norm(dim=1) * T.UP64
        E_g, E_D = _bounds.l2_terms(dq, qn, self.dxmax, self.xmax, self.d)
        margin = (T.MARGIN * (qn + self.xmax) ** 2) if T.MARGIN is not None else T.MARGIN_MULT * E_D
        clock("quantize")
        ch = effective_block(self.N, k, T.CH)
        BN = min(ch, 256)
        blk = block_min(q16, self.xsrc, self.xnF, self.N, BN)
        blk_raw = blk
        gq = ch // BN
        if gq > 1:
            nb = blk.shape[1]
            pad = (-nb) % gq
            if pad:
                blk = torch.cat([blk, torch.full((B, pad), float("inf"), device=self.dev)], 1)
            blk = blk.view(B, -1, gq).amin(2)
        tau = torch.topk(blk, k, dim=1, largest=False).values[:, -1].double()
        # max(0, tau + Qn) + 2 m - Qn, every fp64 add/subtract directed toward +inf, then rounded up to fp32
        thr32 = T.l2_cut_up(tau, qnF, 2.0 * margin)
        thr32 = torch.where(bad | torch.isnan(thr32), torch.full_like(thr32, float("-inf")), thr32).contiguous()
        clock("score")
        if T.L2_FILTER == "sparse":
            r, c = sparse_pairs(self.thr_l2, q16, self.xsrc, self.xnF, self.N, thr32, blk_raw, BN)
        else:
            r, c = self.thr_l2(q16, self.xsrc, self.xnF, self.N, thr32)
        if len(r) > T.MAX_CAND_PER_BATCH:
            raise T.CandidateOverflow(f"{len(r)} candidate pairs for {B} rows")
        o = torch.argsort(r * self.NP + c)
        r, c = r[o], c[o]
        clock("select")
        s = self.ip_scores(q32, r, c)
        g, D = _arith.combine(s, self.xnF[c], qnF[r])
        clock("rescore")
        ncand = len(r)
        per_row = torch.bincount(r, minlength=B) if ncand else torch.zeros(B, dtype=torch.long, device=self.dev)
        Do, Io, amb = assemble_l2(r, c, g, D, B, k, self.n_tiles, self.tile_cols)
        amb |= bad
        route = bad
        self._tail_np = None
        if not self.col_tail_ok and self.col_tail < self.N and ncand:
            tail = torch.zeros_like(amb)
            tail[r[c >= self.col_tail]] = True
            amb |= tail
            route = bad | tail                       # score-exact mode also delegates unverified ragged-tile rows
            if bool(tail.any()):
                self._tail_np = torch.nonzero(tail & ~bad).flatten().cpu().numpy()
        clock("assemble")
        Dn, In = _tf._d2h(Do), _tf._d2h(Io)
        rows = torch.nonzero(amb if T.TIE_ORDER == "faiss" else route).flatten().cpu().numpy()
        clock("d2h")
        st["candidates"] = st.get("candidates", 0) + ncand
        st["cand_row_max"] = max(st.get("cand_row_max", 0), int(per_row.max()) if B else 0)
        st["tie_rows"] = st.get("tie_rows", 0) + int(amb.sum())
        st["bad_rows"] = st.get("bad_rows", 0) + int(bad.sum())
        st["bound_mean"] = float(E_D[:B].mean()) if B else 0.0
        st["bound_max"] = float(E_D[:B].max()) if B else 0.0
        st["margin_mean"] = float(margin[:B].mean()) if B else 0.0
        st["ch_eff"] = ch
        return Dn, In, rows

    # TieEmu-L2
    def emu_usable(self):
        tail_ok = self.col_tail_ok or (_TIEEMU_L2 is not None and
                                       0 < self.N - self.col_tail <= _TIEEMU_L2.RAGGED_FAISS_MAX)
        return (_TIEEMU_L2 is not None and self.fma_ok and tail_ok and getattr(self, "Xlp", None) is not None)

    def _emu(self):
        if self.emu is None:
            self.emu = _TIEEMU_L2.TieEmuL2(self.X32, self.xnF, X16=self.Xlp, dxmax=self.dxmax, xmax=self.xmax,
                                           dev=self.dev, col_tail_chain=self.col_tail_ok,
                                           exact16=getattr(self, "lowp_exact", False))
        return self.emu

    def emu_rows(self, q32, k):
        n = len(q32)
        qn = q32.double().norm(dim=1)
        bad = ~torch.isfinite(qn) | (q32.abs().amax(dim=1) > 6.0e4) | ((qn + self.xmax) ** 2 > 1e37)
        good = torch.nonzero(~bad).flatten()
        D = torch.empty((n, k), dtype=torch.float32, device=self.dev)
        I = torch.empty((n, k), dtype=torch.int64, device=self.dev)
        if len(good):
            De, Ie, st = self._emu().search(q32[good].contiguous(), k, rows_per_pass=_tf.EMU_ROWS_PER_PASS)
            D[good], I[good] = De, Ie
        if len(good) < n:
            badr = torch.nonzero(bad).flatten()
            Df, If = self.faiss_rows(q32[badr], k)
            D[badr], I[badr] = Df, If
            self._emu_last_bad = badr.cpu().numpy()          # per-path counters (emu_faiss_rows)
        return D, I


# ── index classes ────────────────────────────────────────────────────────────────────────────────────────────────
class IndexFlatL2(_tf.IndexFlatIP):
    """Host-side flat L2 index (same role as faiss.IndexFlatL2 before index_cpu_to_*_gpu*)."""

    def __init__(self, d, *args):
        super().__init__(d)
        self.metric_type = _faiss.METRIC_L2

    def search(self, x, k, *a, **kw):
        cpu = _faiss.IndexFlatL2(self.d); cpu.add(self._array())
        return cpu.search(np.ascontiguousarray(x, dtype="float32"), k)


class GpuIndexFlatL2(_tf.GpuIndexFlatIP):
    """What index_cpu_to_all_gpus / index_cpu_to_gpu return for an IndexFlatL2."""

    def __init__(self, d, devices, parts=()):
        super().__init__(d, devices, parts)
        self.metric_type = _faiss.METRIC_L2

    def _faiss_index(self):
        if self._faiss_only is None:
            X = self._array()
            cpu = _faiss.IndexFlatL2(self.d); cpu.add(X)
            if len(self.devices) == 1:
                self._res = _faiss.StandardGpuResources()
                self._faiss_only = _faiss.index_cpu_to_gpu(self._res, self.devices[0], cpu)
            else:
                self._faiss_only = _faiss.index_cpu_to_all_gpus(cpu, ngpu=len(self.devices))
        return self._faiss_only

    def _ready(self, k):
        T = _tf
        X = self._array()
        if (len(X) < T.MIN_COLS or not torch.cuda.is_available() or self.mode == "faiss" or not T._HAVE_TRITON
                or T.THRESHOLD is not None or T.TIE_ORDER == "fp64"
                or not T._bounds.acc_height_ok(self.d, T._pad_dim(self.d))):     # Assumption 1: H <= 4d
            if self.mode != "faiss":
                T._log(f"L2, {len(X):,} vectors: outside the checked range, searching with FAISS itself")
            self.mode = "faiss"
            return None
        if self._shards is None:
            NP = -(-len(X) // T.CH_MAX) * T.CH_MAX
            need = len(X) * self.d * 4 + NP * T._pad_dim(self.d) * 2 + len(X) * 4 + T.RESERVE
            free = min(torch.cuda.mem_get_info(dv)[0] for dv in self.devices)
            nocopy = False
            if need > free and T.LOWP_COPY == "auto":
                need = len(X) * self.d * 4 + len(X) * 4 + T.RESERVE
                nocopy = True
            if need > free:
                T._log(f"L2, {len(X):,} vectors need ~{need/2**30:.0f} GiB per GPU, {free/2**30:.0f} GiB free: FAISS")
                self.mode = "faiss"
                return None
            t = time.time()
            self._shards = [_ShardL2(dv, X) for dv in self.devices]
            for s in self._shards:
                s.force_nocopy = nocopy
            if not all(s.finite and s.absmax <= 6.0e4 and (2 * s.xmax) ** 2 < 1e37 for s in self._shards):
                T._log("L2: index holds non-finite or out-of-range values: FAISS")
                self._shards = None; self.mode = "faiss"; torch.cuda.empty_cache(); return None
            for s in self._shards:
                s.build_lowp("fp16")
            if T.WARM_KERNELS or (T.WARM_KERNELS is None and len(self._shards) > 1):
                for s in self._shards:
                    s.warm_kernels()
            if T.FALLBACK in ("index", "auto"):
                need_i = len(X) * self.d * 4 + T.RESERVE + (12 << 30)
                if T.FALLBACK == "index" or min(torch.cuda.mem_get_info(dv)[0] for dv in self.devices) > need_i:
                    for s in self._shards:
                        s.build_faiss_index(X)
            self.fallback = "index" if self._shards[0].fidx is not None else "bfknn"
            global _TIEEMU_L2
            if T.EMULATE != "off" and _TIEEMU_L2 is None:
                _TIEEMU_L2 = _load_tieemu_l2()
            if T.CALIBRATE:
                self.calibration = [T.calibrate(s) for s in self._shards]
                for c in self.calibration:
                    c["metric"] = "L2"
                    c.setdefault("tieemu", {})["available"] = _TIEEMU_L2 is not None
                if not all(c["ok"] for c in self.calibration):
                    T._log(f"L2 calibration FAILED ({self.calibration}): searching with FAISS")
                    self._shards = None; self.mode = "faiss"; torch.cuda.empty_cache()
                    return None
            self.mode = "anchork"
            T._log(f"L2: {len(X):,} x {self.d} on GPU {self.devices} in {time.time()-t:.1f}s"
                   f"{'; calibration ok' if T.CALIBRATE else ''}")
        return self._shards

    def range_search(self, x, thresh):
        raise NotImplementedError("AnchorK L2: range_search is not implemented")


def _search_guard(self, x, k, *a, **kw):
    if _tf.THRESHOLD is not None:
        raise NotImplementedError("AnchorK L2: THRESHOLD (range-limited top-k) is not implemented")
    return _tf.GpuIndexFlatIP.search(self, x, k, *a, **kw)


GpuIndexFlatL2.search = _search_guard

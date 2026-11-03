"""Independent exact oracles for the canonical contract (shares no code with anchork/canonical.py).
D = RN32(exact score), order (IP: D desc, id asc; L2: D asc, id asc), zero -> +0.

oracle_ip(X, Q, k): fp64 GEMM over all columns, per-pair interval [s - e, s + e] with e = 2 gamma_d(2^-53) ||q|| ||x||
  (twice the rigorous bound), RN32 of both ends (rounded outward); a column is a candidate when RN32(hi) >= the K-th
  largest RN32(lo) of the row; candidates whose two ends differ are evaluated exactly with Python Fractions.
oracle_l2_int(X, Q, k): integer data only: exact integer distances in fp64 (every partial sum is an integer
  < 2^53), exact top-k on the key distance * M + id.
oracle_l2_frac(X, Q, k): any finite data, small sizes: every distance as an exact Fraction, then RN32 and sort.
"""
from fractions import Fraction

import numpy as np
import torch


def _rn32_frac(F):
    if F == 0:
        return np.float32(0.0)
    c0 = np.float32(float(F))
    cand = [np.nextafter(c0, np.float32(-np.inf)), c0, np.nextafter(c0, np.float32(np.inf))]
    best = None
    for c in cand:
        if not np.isfinite(c):
            continue
        dd = abs(Fraction(float(c)) - F)
        if best is None or dd < best[1] or (dd == best[1] and int(np.float32(c).view(np.uint32)) % 2 == 0):
            best = (c, dd)
    return np.float32(best[0]) + np.float32(0.0)


def _exact_ip(q, x):
    return sum((Fraction(float(a)) * Fraction(float(b)) for a, b in zip(q, x)), Fraction(0))


def _exact_l2(q, x):
    return sum(((Fraction(float(a)) - Fraction(float(b))) ** 2 for a, b in zip(q, x)), Fraction(0))


def _nextafter64(t, up):
    return torch.nextafter(t, torch.full_like(t, float("inf") if up else float("-inf")))


def oracle_ip(X, Q, k, dev="cuda", chunk=1 << 18, stats=None):
    X = np.ascontiguousarray(X, np.float32); Q = np.ascontiguousarray(Q, np.float32)
    N, d = X.shape
    B = len(Q)
    u = 2.0 ** -53
    gam = 2 * (d * u / (1 - d * u))
    q64 = torch.from_numpy(Q).to(dev).double()
    qn = q64.norm(dim=1) * (1 + 2.0 ** -20)
    # pass 1: K-th largest lower RN32 value per row
    best = None
    for a in range(0, N, chunk):
        x64 = torch.from_numpy(X[a:a + chunk]).to(dev).double()
        s = q64 @ x64.T
        e = gam * qn[:, None] * (x64.norm(dim=1) * (1 + 2.0 ** -20))[None, :]
        lo = _nextafter64(s - e, False).float()
        v = torch.topk(lo, min(k, lo.shape[1]), dim=1).values
        best = v if best is None else torch.topk(torch.cat([best, v], 1), min(k, best.shape[1] + v.shape[1]), 1).values
    kth = best[:, -1]
    D = np.empty((B, k), np.float32); I = np.empty((B, k), np.int64)
    rows_r, rows_c, rows_lo, rows_hi = [], [], [], []
    for a in range(0, N, chunk):
        x64 = torch.from_numpy(X[a:a + chunk]).to(dev).double()
        s = q64 @ x64.T
        e = gam * qn[:, None] * (x64.norm(dim=1) * (1 + 2.0 ** -20))[None, :]
        lo = _nextafter64(s - e, False).float() + 0.0
        hi = _nextafter64(s + e, True).float() + 0.0
        r, c = torch.nonzero(hi >= kth[:, None], as_tuple=True)
        rows_r.append(r.cpu().numpy()); rows_c.append(c.cpu().numpy() + a)
        rows_lo.append(lo[r, c].cpu().numpy()); rows_hi.append(hi[r, c].cpu().numpy())
    r = np.concatenate(rows_r); c = np.concatenate(rows_c)
    lo = np.concatenate(rows_lo); hi = np.concatenate(rows_hi)
    val = lo.copy()
    amb = np.nonzero(lo != hi)[0]
    for i in amb:
        val[i] = _rn32_frac(_exact_ip(Q[r[i]], X[c[i]]))
    if stats is not None:
        stats["oracle_candidates"] = int(len(r)); stats["oracle_exact_pairs"] = int(len(amb))
    o = np.lexsort((c, -val.astype(np.float64), r))
    r, c, val = r[o], c[o], val[o]
    starts = np.searchsorted(r, np.arange(B))
    for i in range(B):
        D[i] = val[starts[i]:starts[i] + k]; I[i] = c[starts[i]:starts[i] + k]
    return D, I


def oracle_l2_int(X, Q, k, dev="cuda", chunk=1 << 18):
    X = np.ascontiguousarray(X, np.float32); Q = np.ascontiguousarray(Q, np.float32)
    assert (X == np.round(X)).all() and (Q == np.round(Q)).all()
    N, d = X.shape
    q64 = torch.from_numpy(Q).to(dev).double()
    qq = (q64 * q64).sum(1)
    M = 1 << max(1, int(N - 1).bit_length())
    best_d = None
    for a in range(0, N, chunk):
        x64 = torch.from_numpy(X[a:a + chunk]).to(dev).double()
        dist = qq[:, None] + (x64 * x64).sum(1)[None, :] - 2.0 * (q64 @ x64.T)
        assert float(dist.max()) < 2 ** 24 and float(dist.min()) >= 0
        ids = torch.arange(a, a + len(x64), device=dev, dtype=torch.float64)[None, :].expand_as(dist)
        key = dist * float(M) + ids                       # exact: dist * M + id < 2^53 (checked)
        if float(dist.max()) * M >= 2 ** 53:
            raise ValueError("key range")
        v, j = torch.topk(key, min(k, key.shape[1]), dim=1, largest=False)
        best_d = v if best_d is None else torch.topk(torch.cat([best_d, v], 1), k, 1, largest=False).values
    key = best_d.cpu().numpy()
    Dv = np.floor(key / float(M))
    Iv = (key - Dv * float(M)).astype(np.int64)
    return Dv.astype(np.float32), Iv


def oracle_l2_frac(X, Q, k):
    X = np.ascontiguousarray(X, np.float32); Q = np.ascontiguousarray(Q, np.float32)
    B = len(Q)
    D = np.empty((B, k), np.float32); I = np.empty((B, k), np.int64)
    for i in range(B):
        vals = np.array([_rn32_frac(_exact_l2(Q[i], X[j])) for j in range(len(X))], np.float32)
        o = np.lexsort((np.arange(len(X)), vals.astype(np.float64)))[:k]
        D[i] = vals[o]; I[i] = o
    return D, I

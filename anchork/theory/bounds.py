"""Worst-case error budget of the fp16 filter against the fp32 reference score (pure arithmetic, no GPU).

budget(d, Q, X) returns the input, accumulation, output and reference error terms for ||q|| <= Q, ||x|| <= X;
min_eps_topk / min_eps_thr give the smallest per-side margin those terms certify for the top-K cut and for the
threshold cut. The package uses them only with BOUND = "theory"; the default bound is the a-posteriori one in
bounds.py.
"""
import math

UH = 2.0 ** -11          # fp16 unit roundoff (round to nearest)
US = 2.0 ** -24          # fp32 unit roundoff
ETA = 2.0 ** -25         # half the fp16 subnormal spacing (absolute rounding error below 2^-14)
UF32 = 2.0 ** -149       # fp32 subnormal spacing: FAISS's FFMA has no .FTZ, each of its d roundings may add <= 2^-150
EPS_TOPK = 3e-3          # implementation: per-side top-K margin (candidate cut tau - 2*eps*scale)
EPS_THR = 1e-2           # implementation: threshold-mode margin (cut t - eps*scale)


def gamma(n, u):
    assert n * u < 1
    return n * u / (1 - n * u)


def budget(d, Q=1.0, X=1.0, H=None, out_round=UH):
    """Return the error components for ||q|| <= Q, ||x|| <= X.
    H: weighted height of the accumulation tree (Assumption 1); default 4d (block-size agnostic).
    out_round: relative rounding of the fp32 -> fp16 output conversion (u_h for RN, 2u_h for RZ)."""
    if H is None:
        H = 4 * d
    sq = math.sqrt(d)
    e_in = (2 * UH + UH ** 2) * Q * X + ETA * sq * (1 + UH) * (Q + X) + ETA ** 2 * d     # Lemma 1
    Qt, Xt = (1 + UH) * Q + ETA * sq, (1 + UH) * X + ETA * sq                             # ||fl16(q)||, ||fl16(x)||
    alpha = math.expm1(H * US)                                                          # Lemma 2
    e_acc = alpha * Qt * Xt
    e_out = out_round * (1 + alpha) * Qt * Xt + ETA                                     # fp16 output (top-K mode)
    e_ref = gamma(d, US) * Q * X + d * UF32                                             # Higham (3.5) + underflow
    return dict(d=d, Q=Q, X=X, H=H, alpha=alpha, input=e_in, accumulation=e_acc, output=e_out, reference=e_ref,
                E_thr=e_in + e_acc + e_ref, E_topk=e_in + e_acc + e_out + e_ref)


def min_eps_topk(b, scale):
    """smallest per-side eps with 2E + rho <= 2 eps scale, rho = (u_h + 2u_s)(|tau| + 2 eps scale) + eta the
    error of forming the cut fl16(fl32(tau - 2 eps scale)), |tau| <= (1+gamma_d)QX + E (Theorem 2)."""
    E = b["E_topk"]
    tau = (1 + gamma(b["d"], US)) * b["Q"] * b["X"] + E      # |tau| <= |s_j| + E
    r = UH + 2 * US
    return (2 * E + r * tau + ETA) / (2 * scale * (1 - r))


def min_eps_thr(b, scale, t=1.0, triton=True):
    """smallest eps with E + rounding(cut) <= eps*scale (Thm 1). Triton compares the fp32 accumulator with an fp32
    cut; the cuBLAS fallback compares fp16 scores with a cut rounded to fp16."""
    if triton:
        return (b["E_thr"] + US * abs(t)) / (scale * (1 - US))
    return (b["E_topk"] + UH * abs(t) + ETA) / (scale * (1 - UH))


def max_safe_d(eps, kind, **kw):
    d = 1
    while True:
        b = budget(d, **kw)
        m = min_eps_topk(b, 1.0) if kind == "topk" else min_eps_thr(b, 1.0)
        if m > eps:
            return d - 1
        d += 1

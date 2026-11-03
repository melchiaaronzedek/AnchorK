"""Synthetic datasets (deterministic, seed-addressable, generated in parallel chunks).

  uniform   random unit vectors (isotropic Gaussian, normalised)
  dup       uniform, then a fraction p of the rows replaced by exact copies (noise=0) or near-copies (tiny noise,
            renormalised) of other rows -- controls how often scores tie
  clust     Gaussian mixture on the sphere: c centres, x = normalise(centre + s * g / sqrt(d))

Queries: uniform -> fresh random vectors; dup / clust -> perturbed copies of random index rows (so they have close
neighbours, and for dup they hit the duplicate groups), plus fresh vectors for the rest.
Spec strings: "uniform:d=128", "dup:d=128:p=0.01:noise=0", "clust:d=512:c=1000:s=0.5"
"""
from concurrent.futures import ThreadPoolExecutor

import numpy as np

CHUNK = 1 << 20


def parse(spec):
    kind, *kv = spec.split(":")
    o = {"kind": kind, "d": 128, "p": 0.0, "noise": 0.0, "c": 1000, "s": 0.5, "seed": 0, "qdup": 0.5}
    for item in kv:
        k, v = item.split("=")
        o[k] = type(o[k])(v) if k in o and not isinstance(o[k], str) else v
    o["d"] = int(o["d"]); o["c"] = int(o["c"]); o["seed"] = int(o["seed"])
    return o


def _normalise(a):
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    return a


def _uniform_chunk(seed, i, n, d):
    rng = np.random.default_rng([seed, i])
    return _normalise(rng.standard_normal((n, d), dtype=np.float32))


def uniform(n, d, seed=0, threads=32):
    out = np.empty((n, d), np.float32)

    def fill(i):
        a = i * CHUNK
        out[a:a + CHUNK] = _uniform_chunk(seed, i, min(CHUNK, n - a), d)
    with ThreadPoolExecutor(threads) as ex:
        list(ex.map(fill, range(-(-n // CHUNK))))
    return out


def centres(c, d, seed):
    return _normalise(np.random.default_rng([seed, 999_999]).standard_normal((c, d), dtype=np.float32))


def clustered(n, d, c, s, seed=0, threads=32):
    C = centres(c, d, seed)
    out = np.empty((n, d), np.float32)

    def fill(i):
        a = i * CHUNK
        m = min(CHUNK, n - a)
        rng = np.random.default_rng([seed, 500_000 + i])
        lab = rng.integers(0, c, m)
        out[a:a + m] = _normalise(C[lab] + (s / np.sqrt(d)) * rng.standard_normal((m, d), dtype=np.float32))
    with ThreadPoolExecutor(threads) as ex:
        list(ex.map(fill, range(-(-n // CHUNK))))
    return out


def duplicates(n, d, p, noise=0.0, seed=0):
    X = uniform(n, d, seed)
    rng = np.random.default_rng([seed, 777])
    m = int(round(p * n))
    if m:
        dst = rng.choice(n, m, replace=False)
        src = rng.integers(0, n, m)
        X[dst] = X[src]                     # sources can themselves be overwritten: groups of size >= 2
        if noise > 0:
            X[dst] = _normalise(X[dst] + noise * rng.standard_normal((m, d), dtype=np.float32))
    return X


def index(spec, n):
    o = parse(spec)
    if o["kind"] == "uniform":
        return uniform(n, o["d"], o["seed"])
    if o["kind"] == "dup":
        return duplicates(n, o["d"], o["p"], o["noise"], o["seed"])
    if o["kind"] == "clust":
        return clustered(n, o["d"], o["c"], o["s"], o["seed"])
    raise ValueError(spec)


def queries(spec, nq, X=None, seed=1):
    o = parse(spec)
    d = o["d"]
    rng = np.random.default_rng([o["seed"], seed, 31337])
    Q = uniform(nq, d, seed=o["seed"] * 1000 + seed + 17)
    if o["kind"] in ("dup", "clust") and X is not None:
        m = int(nq * o["qdup"])
        src = rng.integers(0, len(X), m)
        Q[:m] = _normalise(X[src] + 0.05 / np.sqrt(d) * rng.standard_normal((m, d), dtype=np.float32))
        if o["kind"] == "dup":                 # some queries exactly equal to an index row
            e = m // 4
            Q[:e] = X[src[:e]]
    return Q

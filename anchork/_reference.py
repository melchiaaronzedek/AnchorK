"""Small CPU oracle. Every finite float32 is an integer multiple of 2**-149."""
import numpy as np


def _units(row):
    for raw in row.view(np.uint32).tolist():
        exp = (raw >> 23) & 255
        mantissa = raw & 0x7fffff
        if exp:
            mantissa = (mantissa | (1 << 23)) << (exp - 1)
        yield -mantissa if raw >> 31 else mantissa


def _rounded(value):
    # Products are in units of 2**-298. Keep 24 bits for normals and
    # round directly to the subnormal grid below the smallest normal.
    n = abs(value)
    shift = max(149, n.bit_length() - 24)
    high, low = divmod(n, 1 << shift)
    half = 1 << (shift - 1)
    high += low > half or (low == half and high % 2)
    with np.errstate(over="ignore"):
        return np.float32((-high if value < 0 else high) * 2.0**(shift - 298))


def search(base, queries, k, metric):
    vectors = [tuple(_units(row)) for row in base]
    scores = np.empty((len(queries), k), np.float32)
    ids = np.empty(scores.shape, np.int64)
    for i, row in enumerate(queries):
        query = tuple(_units(row))
        values = []
        for vector in vectors:
            pairs = zip(query, vector)
            exact = (sum(a*b for a, b in pairs) if metric == "ip"
                     else sum((a-b)**2 for a, b in pairs))
            values.append(_rounded(exact))
        values = np.asarray(values)
        ids[i] = np.argsort(-values if metric == "ip" else values, kind="stable")[:k]
        scores[i] = values[ids[i]]
    return scores, ids

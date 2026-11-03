"""Near-duplicate keep / drop rules over neighbour lists (D, I) of a self-join."""
import numpy as np


def edges(D, I, t):
    """(row, neighbour) pairs with similarity >= t, self pairs and padding removed"""
    n = len(D)
    row = np.repeat(np.arange(n), D.shape[1]).reshape(D.shape)
    m = (D.astype(np.float64) >= t) & (I >= 0) & (I != row)
    return row[m], I[m]


def rule_greedy(n, r, c):
    """keep-first: visit rows in order; a kept row removes its not-yet-kept neighbours. Returns the keep mask."""
    o = np.lexsort((c, r))
    r, c = r[o], c[o]
    ptr = np.searchsorted(r, np.arange(n + 1))
    kept = np.zeros(n, bool); removed = np.zeros(n, bool)
    for i in np.unique(r):                                   # rows without edges are kept
        if removed[i]:
            continue
        kept[i] = True
        nb = c[ptr[i]:ptr[i + 1]]
        removed[nb[~kept[nb]]] = True
    return ~removed

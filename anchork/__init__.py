"""AnchorK flat vector index."""
from operator import index as _integer

import numpy as np

__version__ = "1.2.1"
__all__ = ["Index"]


class Index:
    """Exact top-K search. Set gpus=0 for CUDA or gpus=None for the CPU oracle.

    IDs follow insertion order. Use one index from one thread at a time.
    """

    def __init__(self, d, metric="ip", order="canonical", gpus=None, *, parallel=True):
        self.d = _integer(d)
        if self.d < 1 or metric not in ("ip", "l2"):
            raise ValueError("Use a positive dimension and metric 'ip' or 'l2'")
        if order not in ("canonical", "compat"):
            raise ValueError("order must be 'canonical' or 'compat'")
        devices = () if gpus is None else (gpus if isinstance(gpus, (list, tuple)) else [gpus])
        self.gpus = tuple(_integer(g) for g in devices)
        if (gpus is not None and not self.gpus) or len(set(self.gpus)) != len(self.gpus) or any(g < 0 for g in self.gpus):
            raise ValueError("Specify distinct nonnegative GPU numbers")
        if order == "compat" and len(self.gpus) != 1:
            raise ValueError("FAISS compatibility requires exactly one GPU")
        self.metric, self.order = metric, order
        self.parallel = parallel
        self._pool = None
        self.reset()

    def reset(self):
        """Clear the index and restart IDs at zero."""
        if self._pool is not None:
            self._pool.shutdown(wait=True)
            self._pool = None
        self._warm = set()
        self._parts = []
        self._shards = None
        self.ntotal = 0

    def _matrix(self, data):
        if hasattr(data, "detach"):
            data = data.detach().cpu().numpy()
        a = np.asarray(data)
        if a.ndim != 2 or a.shape[1] != self.d:
            raise ValueError(f"Expected shape (n, {self.d})")
        if a.dtype.kind not in "fiub":
            raise TypeError("Expected real numbers")
        a = np.ascontiguousarray(a, dtype=np.float32)
        if not np.isfinite(a).all():
            raise ValueError("Only finite float32 inputs are supported")
        if self.order == "compat" and self.metric == "l2":
            if (a < 0).any() or (a > 255).any() or (a != np.trunc(a)).any():
                raise ValueError("Compatible L2 requires integer values from 0 through 255")
        return a

    def add(self, x):
        """Append a copy of the rows of x."""
        x = self._matrix(x)
        if len(x):
            self._parts.append(x.copy())
            self.ntotal += len(x)
            self._shards = None
            self._warm.clear()

    def search(self, q, k):
        """Return float32 scores and int64 IDs, each of shape (len(q), k)."""
        q = self._matrix(q)
        k = _integer(k)
        if k < 1 or (self.order == "compat" and not 2 <= k <= min(self.ntotal, 1000)):
            raise ValueError("Use positive k, or 2 through min(1000, ntotal) for compat")
        size = min(k, self.ntotal)
        if not size or not len(q):
            fill = -np.inf if self.metric == "ip" else np.inf
            return np.full((len(q), k), fill, np.float32), np.full((len(q), k), -1, np.int64)
        if len(self._parts) > 1:
            self._parts = [np.concatenate(self._parts)]
        if self.gpus:
            from . import _gpu
            scores, ids = _gpu.search(self, q, size)
        else:
            from . import _reference
            scores, ids = _reference.search(self._parts[0], q, size, self.metric)
        if size == k:
            return scores, ids
        pad = ((0, 0), (0, k - size))
        fill = -np.inf if self.metric == "ip" else np.inf
        return np.pad(scores, pad, constant_values=fill), np.pad(ids, pad, constant_values=-1)

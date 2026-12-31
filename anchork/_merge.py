"""Optional host merge for up to eight resident GPU shards."""
import ctypes as ct

import numpy as np


def load_merge(root):
    path = root / "merge/libmerge.so"
    if not path.is_file():
        return None  # Native builds before 1.2.1 use the NumPy merge.
    fn = ct.CDLL(str(path)).anchork_merge_v1
    fn.argtypes = [ct.c_size_t, ct.c_size_t, ct.c_size_t, ct.c_int,
                   ct.POINTER(ct.c_size_t), ct.POINTER(ct.c_void_p),
                   ct.POINTER(ct.c_void_p), ct.c_void_p, ct.c_void_p]
    fn.restype = ct.c_int
    return fn


def merge(fn, results, k, metric):
    groups = len(results)
    rows = results[0][0].shape[0]
    for scores, ids in results:
        if (scores.ndim != 2 or scores.shape[0] != rows or scores.shape != ids.shape
                or scores.dtype != np.float32 or ids.dtype != np.int64
                or not scores.flags.carray or not ids.flags.carray):
            raise ValueError("Unexpected shard layout")
    widths = (ct.c_size_t * groups)(*(s.shape[1] for s, _ in results))
    arrays = ct.c_void_p * groups
    scores = arrays(*(s.ctypes.data for s, _ in results))
    ids = arrays(*(i.ctypes.data for _, i in results))
    out = np.empty((rows, k), dtype=np.float32)
    out_ids = np.empty((rows, k), dtype=np.int64)
    if fn(groups, rows, k, metric == "ip", widths, scores, ids,
          out.ctypes.data, out_ids.ctypes.data):
        raise ValueError("Not enough shard results or unsupported shard count")
    return out, out_ids

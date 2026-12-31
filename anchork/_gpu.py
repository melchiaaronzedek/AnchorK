"""Adapter for the native engine built by run/build_local.sh."""
import importlib
import os
from pathlib import Path
import sys
import threading

import numpy as np

# The research engine reads its output order from a module global.
_lock = threading.RLock()
_engine = None


def _load():
    global _engine
    if _engine is not None:
        return _engine
    path = os.environ.get("ANCHORK_ENGINE")
    if not path:
        raise RuntimeError("Run bash run/build_local.sh and set ANCHORK_ENGINE to the absolute build/local/anchork directory")
    root = Path(path)
    if not root.is_absolute() or not (root / "twinflat/libtdtr.so").is_file():
        raise RuntimeError("ANCHORK_ENGINE must point to a built AnchorK engine")
    root = root.resolve()
    for name in ("twinflat", "v2p_calib"):
        if name in sys.modules and not Path(sys.modules[name].__file__).resolve().is_relative_to(root):
            raise ImportError(f"A different {name} is loaded. Start a fresh Python process.")
    original = sys.path.copy()
    try:
        sys.path[:0] = [str(root), str(root / "addon")]
        engine = importlib.import_module("twinflat")
        pins = importlib.import_module("twinflat._pins")
        if not pins.check()["ok"]:
            raise RuntimeError("Native engine integrity check failed. Rebuild from a clean clone.")
        importlib.import_module("v2p_calib").install(engine)
        if not pins.hooks(engine)["ok"]:
            raise RuntimeError("AnchorK calibration hooks failed verification")
    except BaseException:
        sys.path[:] = original
        raise
    # The engine imports probe and selector modules lazily.
    _engine = engine
    return engine


def search(index, queries, k):
    with _lock:
        engine = _load()
        import torch
        previous = engine.TIE_ORDER
        try:
            engine.TIE_ORDER = "canonical" if index.order == "canonical" else "faiss"
            if index._shards is None:
                constructor = engine.GpuIndexFlatIP if index.metric == "ip" else engine.GpuIndexFlatL2
                n = index.ntotal
                count = min(len(index.gpus), n)
                shards = []
                for i, device in enumerate(index.gpus[:count]):
                    start, end = i*n//count, (i+1)*n//count
                    with torch.cuda.device(device):
                        shard = constructor(index.d, [device], [index._parts[0][start:end]])
                    shards.append((start, end-start, shard))
                index._shards = shards
            results = []
            for device, (offset, length, shard) in zip(index.gpus, index._shards):
                # Canonical L2 and small IP indexes allocate on the current device
                # during the first search. Re-enter it for later queries as well.
                with torch.cuda.device(device):
                    scores, ids = shard.search(queries, min(k, length))
                results.append((scores, ids + offset))
            if len(results) == 1:
                return results[0]
            return _merge(results, k, index.metric)
        finally:
            engine.TIE_ORDER = previous


def _merge(results, k, metric):
    scores, ids = (np.concatenate(group, axis=1) for group in zip(*results))
    rank = np.lexsort((ids, -scores if metric == "ip" else scores), axis=1)[:, :k]
    return np.take_along_axis(scores, rank, 1), np.take_along_axis(ids, rank, 1)

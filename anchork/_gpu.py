"""Adapter for the native engine built by run/build_local.sh."""
from concurrent.futures import ThreadPoolExecutor, wait
import importlib
import os
from pathlib import Path
import sys
import threading

import numpy as np

from ._merge import load_merge, merge

# The research engine reads its output order from a module global.
_lock = threading.RLock()
_engine = None
_host_merge = None


def _load():
    global _engine, _host_merge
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
    _host_merge = load_merge(root)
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
            def run(item):
                device, (offset, length, shard) = item
                with torch.cuda.device(device):
                    scores, ids = shard.search(queries, min(k, length))
                return scores, ids + offset

            tasks = list(zip(index.gpus, index._shards))
            results = _dispatch(index, (len(queries), k), tasks, run)
            if len(results) == 1:
                return results[0]
            if _host_merge is not None and len(results) <= 8:
                return merge(_host_merge, results, k, index.metric)
            return _merge(results, k, index.metric)
        finally:
            engine.TIE_ORDER = previous


def _dispatch(index, key, tasks, run):
    # Calibration and initial graph capture must finish before concurrent replay.
    if len(tasks) == 1 or not index.parallel or key not in index._warm:
        results = [run(task) for task in tasks]
        if len(tasks) > 1:
            index._warm.add(key)
        return results

    if index._pool is None:
        index._pool = ThreadPoolExecutor(max_workers=len(index.gpus), thread_name_prefix="anchork")
    futures = []
    try:
        for task in tasks:
            futures.append(index._pool.submit(run, task))
    finally:
        # Drain all work before the caller restores the engine's global tie order.
        wait(futures)
    return [future.result() for future in futures]


def _merge(results, k, metric):
    scores, ids = (np.concatenate(group, axis=1) for group in zip(*results))
    rank = np.lexsort((ids, -scores if metric == "ip" else scores), axis=1)[:, :k]
    return np.take_along_axis(scores, rank, 1), np.take_along_axis(ids, rank, 1)

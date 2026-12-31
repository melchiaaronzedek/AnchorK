"""Compare one and two CUDA devices, including actual shard placement."""
import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import numpy as np
import torch

from anchork import Index


def placement(index):
    # A score comparison alone cannot detect two shards on the same GPU.
    actual = []
    for _, _, shard in index._shards:
        canonical = shard._canon
        if index.metric == "l2":
            data = canonical.Xi if canonical.int_ok else canonical._X32
        elif shard._shards:
            data = shard._shards[0].X32
        else:
            data = canonical._Xdev
        actual.append(data.device.index)
    if tuple(actual) != index.gpus:
        raise AssertionError(f"Expected devices {index.gpus}, found {actual}")


def compare(single, split, queries, k):
    caller = torch.cuda.current_device()
    expected = single.search(queries, k)
    placement(single)
    # First use of a shape prepares its graphs serially. Check both calls.
    warmup = split.search(queries, k)
    result = split.search(queries, k)
    if split._pool is None:
        raise AssertionError("Parallel path was not exercised")
    if any(a.tobytes() != b.tobytes() for a, b in zip(warmup, expected, strict=True)):
        raise AssertionError("Mismatch during warm-up")
    placement(split)
    if torch.cuda.current_device() != caller:
        raise AssertionError("Search changed the caller's CUDA device")
    for name, ref, got in zip(("scores", "IDs"), expected, result, strict=True):
        if got.shape != ref.shape or got.dtype != ref.dtype:
            raise AssertionError((name, got.shape, ref.shape, got.dtype, ref.dtype))
        if got.tobytes() != ref.tobytes():
            raw = np.dtype(f"V{got.itemsize}")
            pos = tuple(np.argwhere(got.view(raw) != ref.view(raw))[0])
            raise AssertionError((name, pos, ref[pos], got[pos]))
    print(single.metric, split.gpus, "n =", split.ntotal, "k =", k, "passed", flush=True)
    return result


def check(metric, d):
    rng = np.random.default_rng(1729)
    tile = rng.integers(0, 8, (262144, d), dtype=np.uint8).astype(np.float32)
    queries = rng.integers(0, 8, (16, d), dtype=np.uint8).astype(np.float32)
    queries[0] = tile[0]
    single = Index(d, metric, gpus=0)
    split = Index(d, metric, gpus=[0, 1])
    for index in (single, split):
        index.add(tile)
        index.add(tile)
    # Every vector has a duplicate on the other GPU. K=9 splits a tie.
    for k in (2, 9, 10, 100):
        first = compare(single, split, queries, k)
        if k == 9:
            # Reuse the same graph with a different query order.
            saved = tuple(a[::-1].copy() for a in first)
            replay = compare(single, split, queries[::-1].copy(), k)
            if any(a.tobytes() != b.tobytes() for a, b in zip(saved, replay)):
                raise AssertionError("Stale results after reordering queries")
    # Rebuild after a search. The final vector wins for at least one query.
    extra = queries[:1].copy() if metric == "l2" else np.full((1, d), 9, np.float32)
    extra[0, 0] = 9
    for index in (single, split):
        index.add(extra)
    _, ids = compare(single, split, extra, 1)
    if ids[0, 0] != split.ntotal - 1:
        raise AssertionError("Inserted vector did not receive its global ID")
    compare(single, split, queries, 9)


def small(metric):
    # Exercise the small IP path, fractional L2, reversed devices and padding.
    x = np.eye(7, dtype=np.float32) * 0.5
    single = Index(7, metric, gpus=1)
    split = Index(7, metric, gpus=[1, 0])
    for index in (single, split):
        index.add(x)
    compare(single, split, x, 5)
    with torch.cuda.device(1):
        compare(single, split, x, 9)


if __name__ == "__main__":
    if torch.cuda.device_count() < 2:
        raise RuntimeError("Reserve two CUDA devices for this test")
    for metric, d in (("ip", 96), ("l2", 128)):
        small(metric)
        check(metric, d)

"""On one reserved GPU, compare Index with exact integer scores and GPU FAISS."""
import os

# Configure cuBLAS before FAISS or PyTorch can create a handle.
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

# Keep the timing dispatcher from selecting a full FAISS search for small batches.
os.environ["TWINFLAT_AUTO_DISPATCH"] = "0"

import numpy as np
import torch
import faiss

from anchork import Index


def compare(index, queries, k, expected):
    result = index.search(queries, k)
    for label, actual, target in zip(("scores", "IDs"), result, expected, strict=True):
        if actual.dtype != target.dtype or actual.shape != target.shape:
            raise AssertionError((label, actual.dtype, actual.shape, target.dtype, target.shape))
        if actual.tobytes() != target.tobytes():
            raw = np.dtype(f"V{actual.itemsize}")
            mismatch = actual.view(raw) != target.view(raw)
            pos = tuple(np.argwhere(mismatch)[0])
            raise AssertionError((index.metric, index.order, k, label, pos, actual[pos], target[pos]))
    print(index.metric, index.order, "n =", index.ntotal, "k =", k, "passed", flush=True)


def check(metric, d):
    rng = np.random.default_rng(42)
    tile = rng.integers(0, 8, size=(262144, d), dtype=np.uint8).astype(np.float32)
    q = rng.integers(0, 8, size=(16, d), dtype=np.uint8).astype(np.float32)
    q[0] = tile[0]
    resources = faiss.StandardGpuResources()
    cpu = (faiss.IndexFlatIP if metric == "ip" else faiss.IndexFlatL2)(d)
    gpu = faiss.index_cpu_to_gpu(resources, 0, cpu)
    canonical = Index(d, metric, gpus=0)
    compatible = Index(d, metric, order="compat", gpus=0)

    # Each sum is a small integer, exactly representable in float32.
    values = q @ tile.T
    if metric == "l2":
        values = (q*q).sum(1)[:, None] + (tile*tile).sum(1) - 2*values
    for _ in range(2):
        gpu.add(tile)
        canonical.add(tile)
        compatible.add(tile)
    # Duplicating the tile forces a tie across the K=9 cutoff.
    scores = np.tile(values, 2)
    rank = np.argsort(-scores if metric == "ip" else scores, kind="stable")
    for k in (2, 9, 10, 100):
        ids = rank[:, :k].astype(np.int64, copy=False)
        exact = np.take_along_axis(scores, ids, axis=1), ids
        reference = gpu.search(q, k)
        compare(canonical, q, k, exact)
        compare(compatible, q, k, reference)
        compare(canonical, q, k, exact)
    for ix in (canonical, compatible):
        ix.reset()
        if ix.ntotal != 0:
            raise AssertionError("reset left vectors in the index")


if __name__ == "__main__":
    if not torch.cuda.is_available() or faiss.__version__ != "1.8.0":
        raise RuntimeError("Use a CUDA device and GPU FAISS 1.8.0")
    print(torch.cuda.get_device_name(), torch.__version__, faiss.__version__)
    check("ip", 96)
    check("l2", 128)

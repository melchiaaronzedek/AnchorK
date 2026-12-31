"""Run explicitly on one reserved GPU in the native build environment."""
import os

# Configure cuBLAS before FAISS or PyTorch can create a handle.
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import numpy as np
import faiss
from anchork import Index


def check(metric, d):
    rng = np.random.default_rng(42)
    x = rng.integers(0, 8, size=(65536, d)).astype(np.float32)
    x[32768:] = x[:32768]
    q = rng.integers(0, 8, size=(16, d)).astype(np.float32)
    q[0] = x[0]
    values = q @ x.T
    if metric == "l2":
        values = (q*q).sum(1)[:, None] + (x*x).sum(1) - 2*values
    ids = np.argsort(-values if metric == "ip" else values, kind="stable")[:, :10]
    scores = np.take_along_axis(values, ids, axis=1)
    resources = faiss.StandardGpuResources()
    cpu = (faiss.IndexFlatIP if metric == "ip" else faiss.IndexFlatL2)(d)
    gpu = faiss.index_cpu_to_gpu(resources, 0, cpu)
    gpu.add(x)
    reference = gpu.search(q, 10)
    canonical = Index(d, metric, gpus=0)
    compatible = Index(d, metric, order="compat", gpus=0)
    for ix in (canonical, compatible):
        ix.add(x[:32768])
        ix.add(x[32768:])
    for ix, expected in [(canonical, (scores, ids)), (compatible, reference), (canonical, (scores, ids))]:
        for actual, target in zip(ix.search(q, 10), expected):
            if actual.dtype != target.dtype or actual.shape != target.shape or actual.tobytes() != target.tobytes():
                raise AssertionError((metric, ix.order, actual.dtype, target.dtype))
        print(metric, ix.order, "passed")


if __name__ == "__main__":
    check("ip", 96)
    check("l2", 128)

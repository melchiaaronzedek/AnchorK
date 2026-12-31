"""Warm canonical Index latency on one GPU and two sequential or parallel shards."""
import json
import os
from statistics import median
from time import perf_counter_ns

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import numpy as np
import torch

from anchork import Index


def benchmark(metric, d, n):
    k = 10
    rng = np.random.default_rng(1729)

    def data(rows):
        if metric == "ip":
            return rng.standard_normal((rows, d), dtype=np.float32)
        return rng.integers(0, 256, (rows, d), dtype=np.uint8).astype(np.float32)

    single = Index(d, metric, gpus=0)
    split = Index(d, metric, gpus=[0, 1])
    base = data(n)
    single.add(base)
    split.add(base)
    del base
    modes = ["single", "sequential", "parallel"]
    for batch in (16, 256, 2048):
        q = data(batch)
        ref = tuple(v.copy() for v in single.search(q, k))
        samples = {name: [] for name in modes}
        for turn in range(-4, 21):
            # Rotate the order. Both two-device cases use the same resident shards.
            start = turn % 3
            for name in modes[start:] + modes[:start]:
                ix = single if name == "single" else split
                split.parallel = name == "parallel"
                begin = perf_counter_ns()
                result = ix.search(q, k)
                elapsed = (perf_counter_ns() - begin) / 1e6
                for got, expected in zip(result, ref, strict=True):
                    if (got.shape != expected.shape or got.dtype != expected.dtype
                            or got.tobytes() != expected.tobytes()):
                        raise AssertionError((metric, batch, name, turn, got.dtype))
                if turn >= 0:
                    samples[name].append(elapsed)
        print(json.dumps(dict(metric=metric, n=n, d=d, k=k, queries=batch,
                              median_ms={m: median(t) for m, t in samples.items()},
                              samples_ms=samples)), flush=True)
    split.reset()
    single.reset()


if __name__ == "__main__":
    if torch.cuda.device_count() < 2:
        raise RuntimeError("Reserve two GPUs")
    print(torch.cuda.get_device_name(0), torch.cuda.get_device_name(1), torch.__version__)
    for n in (2**21, 2**24):
        benchmark("ip", 96, n)
        benchmark("l2", 128, n)

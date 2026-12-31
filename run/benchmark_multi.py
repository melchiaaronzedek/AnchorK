"""Warm canonical Index latency, including the host merge."""
import argparse
import gc
import json
import os
from statistics import median
from time import perf_counter_ns

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import numpy as np
import torch

from anchork import Index


def check_placement(index):
    devices = []
    for _, _, shard in index._shards:
        if index.metric == "ip":
            data = shard._shards[0].X32 if shard._shards else shard._canon._Xdev
        else:
            data = shard._canon.Xi if shard._canon.int_ok else shard._canon._X32
        devices.append(data.device.index)
    if tuple(devices) != index.gpus:
        raise AssertionError((devices, index.gpus))


def benchmark(metric, d, n, scale):
    k = 10
    rng = np.random.default_rng(1729)

    def data(rows):
        if metric == "ip":
            return rng.standard_normal((rows, d), dtype=np.float32)
        return rng.integers(0, 256, (rows, d), dtype=np.uint8).astype(np.float32)

    counts = (1, 2, 4, 8) if scale else (1, 2)
    indexes = {g: Index(d, metric, gpus=list(range(g))) for g in counts}
    base = data(n)
    for ix in indexes.values():
        ix.add(base)
    del base
    modes = ({str(g): g for g in counts} if scale else
             {"single": 1, "sequential": 2, "parallel": 2})
    names = list(modes)
    for batch in (16, 256, 2048):
        q = data(batch)
        ref = tuple(v.copy() for v in indexes[1].search(q, k))
        samples = {name: [] for name in modes}
        for turn in range(-4, 21):
            # Rotate the order. Each device count reuses its resident shards.
            start = turn % len(names)
            for name in names[start:] + names[:start]:
                ix = indexes[modes[name]]
                ix.parallel = name != "sequential"
                begin = perf_counter_ns()
                result = ix.search(q, k)
                elapsed = (perf_counter_ns() - begin) / 1e6
                for got, expected in zip(result, ref, strict=True):
                    if (got.shape != expected.shape or got.dtype != expected.dtype
                            or got.tobytes() != expected.tobytes()):
                        raise AssertionError((metric, batch, name, turn, got.dtype))
                if turn == -4:
                    check_placement(ix)
                if turn >= 0:
                    samples[name].append(elapsed)
        print(json.dumps(dict(metric=metric, n=n, d=d, k=k, queries=batch,
                              median_ms={m: median(t) for m, t in samples.items()},
                              samples_ms=samples)), flush=True)
    for ix in indexes.values():
        ix.reset()
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale", action="store_true", help="Compare 1, 2, 4 and 8 GPUs")
    args = parser.parse_args()
    required = 8 if args.scale else 2
    if torch.cuda.device_count() < required:
        raise RuntimeError(f"Reserve {required} GPUs")
    print([torch.cuda.get_device_name(i) for i in range(required)], torch.__version__)
    for n in (2**21, 2**24):
        benchmark("ip", 96, n, args.scale)
        benchmark("l2", 128, n, args.scale)

# Canonical search on up to eight H200s

For 16,777,216 vectors and 2,048 queries, four GPUs gave the lowest median for inner product (6.91 ms) and eight for squared L2 (5.21 ms). For 2,097,152 vectors, one GPU won at 16 and 256 queries and two GPUs won at 2,048. These are single-host measurements from one run per implementation.

Median milliseconds per call to `Index.search` at K = 10. Lower times are better. Speedups divide the one-GPU time by the corresponding multi-GPU time.

| Vectors | Metric | Queries | 1 GPU | 2 GPUs | 4 GPUs | 8 GPUs | 4 vs 1 | 8 vs 1 |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
| 2,097,152 | IP | 16 | 0.408 | 0.735 | 0.727 | 1.746 | 0.56× | 0.23× |
| 2,097,152 | IP | 256 | 0.601 | 0.863 | 1.107 | 2.154 | 0.54× | 0.28× |
| 2,097,152 | IP | 2,048 | 3.419 | 3.040 | 3.308 | 4.434 | 1.03× | 0.77× |
| 2,097,152 | L2 | 16 | 0.361 | 0.511 | 0.674 | 1.565 | 0.54× | 0.23× |
| 2,097,152 | L2 | 256 | 0.676 | 0.731 | 1.002 | 2.041 | 0.68× | 0.33× |
| 2,097,152 | L2 | 2,048 | 2.997 | 2.655 | 2.729 | 3.540 | 1.10× | 0.85× |
| 16,777,216 | IP | 16 | 1.044 | 1.013 | 1.101 | 2.007 | 0.95× | 0.52× |
| 16,777,216 | IP | 256 | 1.956 | 1.572 | 1.684 | 3.182 | 1.16× | 0.61× |
| 16,777,216 | IP | 2,048 | 17.021 | 10.006 | 6.913 | 7.164 | 2.46× | 2.38× |
| 16,777,216 | L2 | 16 | 1.191 | 1.017 | 0.995 | 1.793 | 1.20× | 0.66× |
| 16,777,216 | L2 | 256 | 2.146 | 1.638 | 1.419 | 2.091 | 1.51× | 1.03× |
| 16,777,216 | L2 | 2,048 | 15.048 | 8.893 | 5.975 | 5.206 | 2.52× | 2.89× |

## Host merge

Each shard supplies a sorted list. The native merge compares the heads of those lists, takes the best candidate and advances only that list. When scores tie, the smaller global ID wins. It stops after K selections. The original NumPy implementation concatenates all lists and sorts them by score and ID.

The two runs below used the same workload on the same host. Each time covers the entire API call, so differences also include run-to-run variation.

| Vectors | Metric | Queries | 4 GPUs, NumPy | 4 GPUs, native | 8 GPUs, NumPy | 8 GPUs, native |
|---:|:---|---:|---:|---:|---:|---:|
| 2,097,152 | IP | 16 | 1.170 | 0.727 | 2.116 | 1.746 |
| 2,097,152 | IP | 256 | 1.760 | 1.107 | 3.530 | 2.154 |
| 2,097,152 | IP | 2,048 | 5.520 | 3.308 | 11.019 | 4.434 |
| 2,097,152 | L2 | 16 | 0.843 | 0.674 | 1.874 | 1.565 |
| 2,097,152 | L2 | 256 | 1.406 | 1.002 | 2.863 | 2.041 |
| 2,097,152 | L2 | 2,048 | 5.138 | 2.729 | 9.177 | 3.540 |
| 16,777,216 | IP | 16 | 1.170 | 1.101 | 2.347 | 2.007 |
| 16,777,216 | IP | 256 | 2.110 | 1.684 | 3.646 | 3.182 |
| 16,777,216 | IP | 2,048 | 9.357 | 6.913 | 12.237 | 7.164 |
| 16,777,216 | L2 | 16 | 1.121 | 0.995 | 2.019 | 1.793 |
| 16,777,216 | L2 | 256 | 1.698 | 1.419 | 2.983 | 2.091 |
| 16,777,216 | L2 | 2,048 | 8.175 | 5.975 | 10.903 | 5.206 |

## Reproduction

Build the native libraries from this checkout and follow the [GPU setup](../README.md#search-on-a-gpu). On a single host with eight available GPUs, run

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 tests/gpu_multi.py --gpus 4
python3 tests/gpu_multi.py --gpus 8
python3 run/benchmark_multi.py --scale
```

[The benchmark](../run/benchmark_multi.py) uses 96-dimensional standard normal float32 vectors for inner product and 128-dimensional integer vectors in [0, 255] stored as float32 for squared L2. It uses NumPy seed 1729. The single-GPU index stores every vector. Multi-GPU indexes divide the same array into contiguous shards. Each configuration keeps its index resident.

The runs used eight idle H200s on one host, PyTorch 2.6.0+cu124 and GPU FAISS 1.8.0. The starting device count rotates every round. Four warm-ups per configuration precede 21 timed searches. Wall time includes host inputs, device work, result transfer and merging. It excludes construction, initial calibration and the byte check. Every warm-up and timed call must reproduce the single-GPU float32 scores and int64 IDs byte for byte. The script checks where the shards reside.

[Raw timings](scaling_samples.json) cover the Python API on synthetic data. The PDP paper uses separate workloads and measurements.

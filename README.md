# AnchorK

[![DOI](docs/doi.svg)](https://doi.org/10.5281/zenodo.25833397)

AnchorK ran **up to 20.8× faster than GPU FAISS 1.8.0** while returning **byte-identical scores and IDs**, including the order of ties. On Deep 50M, one NVIDIA H200 answered 512 held-out queries in 14.7 ms at K = 10.

Across eight collections, the speedup over FAISS ranged from **3.03× to 20.8×** (median **11.2×**) in FAISS-compatible order. With canonical ordering, which gives the smaller ID priority on ties, the speedup ranged from **13.8× to 32.4×** (median **27.1×**).

These figures come from Table IV of the PDP 2027 paper. See the [recorded measurements](reference/audit.csv) and the [original software archive](https://doi.org/10.5281/zenodo.25809257).

## How AnchorK searches

AnchorK supports inner product and squared Euclidean distance. A tensor-core scan uses fp16 inputs and fp32 accumulation. An error bound rules out vectors that cannot reach the top K.

* **Canonical order** rounds each exact score once to float32. The smaller vector ID wins a tie.
* **FAISS-compatible order** reproduces the scores and IDs of a pinned GPU FAISS 1.8.0 build, including its choice at a tie. Across GPUs, the paper’s guarantee requires the same GPU type and arithmetic environment, tile-aligned partitions and K ≥ 2. It covers inner product and integer squared L2.

## Install

Use Python 3.10 or newer. The package installs NumPy and includes an exact CPU reference for small examples.

```sh
git clone https://github.com/melchiaaronzedek/AnchorK.git
cd AnchorK
python3 -m pip install .
```

## Use

```python
import anchork

index = anchork.Index(2, metric="ip")
index.add([[1, 0], [0, 1]])
index.add([[1, 1]])
scores, ids = index.search([[1, 1]], k=2)
print(ids.tolist())     # [[2, 0]]
print(scores.tolist())  # [[2.0, 1.0]]
```

The query matches vector 2. Vectors 0 and 1 tie for second place, so canonical order keeps ID 0. Run `python3 examples/ties.py` to see the same example with both metrics.

* `Index(d, metric="ip", order="canonical", gpus=None)` accepts inner product (`"ip"`) or squared Euclidean distance (`"l2"`).
* `add(x)` copies an array of shape `(n, d)`. IDs start at zero and continue across calls. `index.ntotal` counts the stored vectors. `reset()` clears them.
* `search(q, k)` takes a matrix of queries and returns float32 scores and int64 IDs of shape `(len(q), k)`. Inputs must be finite after conversion to float32. Canonical search pads missing IDs with −1 and scores with −∞ for IP or +∞ for L2.

The CPU reference uses integer arithmetic and visits every vector. For large collections use the GPU engine. Run `python3 -m unittest discover -s tests` for the CPU tests.

## Search on a GPU

The Python package connects to the native engine built from this checkout. Keep that build available after installation. Use Linux, CUDA 12.4, GCC and GPU FAISS 1.8.0. The research environment used Python 3.12, NumPy 1.26.4, PyTorch 2.6.0+cu124 and Triton 3.2.0. The build targets SM90 by default. Set `CUDA_HOME` to the CUDA toolkit directory.

```sh
bash run/build_local.sh
export ANCHORK_ENGINE="$PWD/build/local/anchork"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python3 review/gpu_smoke.py
python3 review/selector_test.py
python3 tests/gpu_index.py
python3 tests/gpu_tiles.py
```

The first search compiles kernels and calibrates the GPU. This can take several minutes. The [API test](tests/gpu_index.py) checks both orders with the default dispatcher. The [two-tile test](tests/gpu_tiles.py) disables automatic full-search dispatch and inserts the same 262,144 vectors twice. At K = 9 a tie crosses the cutoff, so the test checks which copy survives. It compares canonical results with an independent integer calculation and compatible results with GPU FAISS 1.8.0. Both scores and IDs must match byte for byte.

Set both variables in each new shell before starting Python. The cuBLAS workspace setting must be in effect before FAISS or PyTorch initializes CUDA. Use a trusted build since the adapter imports code from this directory.

```python
import anchork
import numpy as np

x = np.load("base.npy")
q = np.load("queries.npy")
index = anchork.Index(x.shape[1], metric="ip", gpus=0)
index.add(x)
scores, ids = index.search(q, 10)
```

Use `gpus=[0, 1]` to split a canonical index over two devices. The first search for each query batch size and K prepares the shards one at a time. Subsequent calls search them concurrently and merge the results by score and global ID. Adding vectors or resetting the index clears the warm-up state. Pass `parallel=False` to search sequentially. Each index accepts one caller at a time.

For GPU FAISS order use `order="compat", gpus=0`. The public compatibility interface supports one GPU and K from 2 through min(1000, ntotal). Compatible L2 requires integer inputs in [0, 255].

### Check multi-GPU search

Use a fresh build from this checkout. Older builds can capture graphs on the wrong device. With two GPUs allocated and the environment above, run

```sh
python3 tests/gpu_multi.py
```

The test checks which GPU holds each shard and compares scores and IDs byte for byte with a single GPU. It covers inner product and squared L2, ties across shards, reversed device order, and an uneven split after adding a vector. Device numbers refer to the GPUs visible to the process.

For four or eight devices, use `gpus=list(range(4))` or `gpus=list(range(8))`. Run the corresponding test with `python3 tests/gpu_multi.py --gpus 4` or `--gpus 8`.

### Benchmark GPU scaling

On eight GPUs, run `python3 run/benchmark_multi.py --scale` to compare 1, 2, 4 and 8 GPUs on the same data. Allow 160 GiB of host memory to keep all four indexes resident. The benchmark checks device placement and compares every score and ID with the single-GPU result. See [H200 scaling and raw timings](docs/scaling.md).

A fresh build includes the native CPU merge for up to eight shards. It reads the next candidate from each sorted list and stops after K selections. Older builds without this library use the NumPy merge.

### Compare parallel and sequential search

Run `python3 run/benchmark_multi.py` on two idle GPUs. The script compares a single GPU with sequential and parallel searches over the same two shards. It uses 2,097,152 and 16,777,216 vectors at K = 10. It rotates the three modes, checks scores and IDs against a single GPU, and reports 21 host-to-host search times after four warm-ups per mode. Timings include the CPU merge. The input arrays are generated locally. Allow 80 GiB of host memory for the larger cases. See [the original two-GPU measurements with the NumPy merge](docs/h200.md).

## Compare with FAISS

The build writes a separate copy of the engine and five native libraries to `build/local`. The selector test compares scores and IDs byte for byte with FAISS at K = 2, 10 and 100.

[Generate two identical tiles](examples/inputs.py) to put tied vectors on opposite sides of a tile boundary. The example writes about 193 MiB under `build/example`. Run each search in a separate process on one available GPU.

```sh
python3 examples/inputs.py
bench=build/local/run/benchmark.py
dir=build/example
python3 "$bench" "$dir/base.npy" "$dir/queries.npy" --mode faiss --output "$dir/faiss.npz"
python3 "$bench" "$dir/base.npy" "$dir/queries.npy" --mode compatible --compare "$dir/faiss.npz" --output "$dir/compatible.npz"
python3 "$bench" "$dir/base.npy" "$dir/queries.npy" --mode canonical --output "$dir/canonical.npz"
```

The default is inner product with K = 10. Compatible mode exits with an error if either array differs from FAISS. To inspect the first query, run

```python
import numpy as np

with np.load("build/example/canonical.npz") as result:
    print(result["I"][0])  # vector IDs
    print(result["D"][0])  # scores
```

For your own data, supply float32 NumPy arrays of shape `(n, d)` and `(queries, d)`. Use `-k` to change K. For integer squared L2, use values from 0 to 255 and add `--metric l2` to every command. Choose fresh output names on subsequent runs.

The benchmark reports the first call separately, skips seven warm-ups and reports the median of seven timed searches. These are single-GPU timings. The distributed measurements are in the [archive](https://doi.org/10.5281/zenodo.25809257).

## Reproduce the tables

From the repository root, run these commands with Python 3.10 or newer. No GPU, datasets or third-party Python packages are needed.

```sh
sha256sum -c SHA256SUMS
python3 review/verify.py --strict
```

The script recomputes 220 table entries and two speedups from saved measurements. It compares each result at the precision printed in the paper and checks the [CSV](reference/audit.csv). A successful run ends with `Strict audit passed for all 222 unique entries.`

See [measurement sources](DATA.md) and [worked rounding examples](TRACE.md). To redraw Figure 4 as PDF and PNG in `build/`, run

```sh
python3 -m pip install -r requirements-plots.txt
python3 run/figure.py
```

## Code and citation

Start with the [scan](anchork/twinflat/_fused.py), [error bounds and cuts](anchork/twinflat/core.py), [canonical scoring](anchork/twinflat/canonical.py) or [CUDA selectors](anchork/tieemu). Run `python3 -B review/cpu.py` in the search environment to test rounding, cuts and ordering.

For the Python API and the multi-GPU benchmarks, cite [AnchorK 1.2.1](https://doi.org/10.5281/zenodo.25833397). For the engine and measurements used in the PDP 2027 paper, cite the [original paper archive](https://doi.org/10.5281/zenodo.25809257).

See [CITATION.cff](CITATION.cff), the [MIT license](LICENSE) and [third-party notices](NOTICE).

# AnchorK

[![DOI](docs/doi.svg)](https://doi.org/10.5281/zenodo.25809257)

AnchorK finds the K nearest vectors to each query on NVIDIA GPUs. It supports inner product and squared Euclidean distance. A tensor-core scan uses fp16 inputs and fp32 accumulation. An error bound lets AnchorK discard vectors that cannot reach the top K.

Two searches can agree on every score and still return different neighbours. If two vectors tie for the last place, which one stays?

* **Canonical order** rounds each exact score once to float32. The smaller vector ID wins a tie.
* **FAISS-compatible order** reproduces the scores and IDs of a pinned GPU FAISS 1.8.0 build, including its choice at a tie. Across GPUs, the paper’s guarantee requires the same GPU type and arithmetic environment, tile-aligned partitions and K ≥ 2. It covers inner product and integer squared L2.

## Try a tie on the CPU

```sh
git clone https://github.com/melchiaaronzedek/AnchorK.git
cd AnchorK
```

The example uses NumPy, PyTorch, Triton and FAISS. We tested it with Python 3.12, NumPy 1.26.4, PyTorch 2.6.0, Triton 3.2.0 and GPU FAISS 1.8.0. It runs with CUDA disabled. To check the paper’s numbers using only Python, skip to [Reproduce the tables](#reproduce-the-tables).

```sh
python3 examples/ties.py
```

The query is (1, 1). Vector 2 matches it exactly. Vectors 0 and 1 are (1, 0) and (0, 1). They tie for second place under both metrics, so canonical order keeps ID 0. Each line gives the metric, IDs and scores.

```text
ip [2, 0] [2.0, 1.0]
l2 [2, 0] [0.0, 1.0]
```

[The example](examples/ties.py) scores all three vectors with AnchorK’s exact arithmetic routines. The GPU search below uses the tensor-core filter.

## Search on a GPU

Use a clean Linux checkout with the Python packages above, GPU FAISS, GCC and the CUDA 12.4 toolkit. The build targets SM90 by default. We tested the build with GCC 11.4 and CUDA 12.4.131 for H200. Set `CUDA_HOME` to the toolkit directory.

```sh
bash run/build_local.sh
python3 review/gpu_smoke.py
python3 review/selector_test.py
```

The build writes a separate copy of the engine and four native libraries to `build/local`. The selector test compares scores and IDs byte for byte with FAISS at K = 2, 10 and 100.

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

Cite the [PDP 2027 software archive](https://doi.org/10.5281/zenodo.25809257). See [CITATION.cff](CITATION.cff), the [MIT license](LICENSE) and [third-party notices](NOTICE).

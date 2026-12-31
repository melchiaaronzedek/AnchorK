# AnchorK · PDP 2027

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25809257.svg)](https://doi.org/10.5281/zenodo.25809257)

[Archived software and measurements](https://zenodo.org/records/25809257) · [Numerical audit](reference/audit.csv) · [MIT license](LICENSE)

Research artifact for **Fast Distributed Exact Nearest-Neighbour Search with Fused GPU Kernels and Decomposition-Invariant Selection**, main track 126, camera-ready cr_v14.

AnchorK screens on fp16 tensor cores, retains candidates at a conservative cut and rescores in fp32. Compatible mode anchors tied results to slots in the pinned FAISS selector. Its distributed guarantee requires the paper’s tile alignment, same GPU type, arithmetic assumptions and K ≥ 2 for inner product or integer squared L2. Canonical mode ranks by the correctly rounded score then ascending identifier. The K=1 measurements do not extend the theorem.

## Replay on a CPU

Run from the repository root with Python 3.10 or later.

    sha256sum -c SHA256SUMS
    python3 review/verify.py
    python3 review/verify.py --strict

The replay checks source identity and all 222 values at printed precision. Strict mode also checks every row against the archived CSV. Both modes fail on any numerical discrepancy. Use --csv with a fresh output path to regenerate the [audit](reference/audit.csv). See [data and methods](DATA.md) for sources, assumptions and scope.

With NumPy and Matplotlib from requirements-plots.txt, run the following to write the phase and scaling figure under build/.

    python3 run/figure.py

With the paper environment (Python 3.12, PyTorch 2.6.0, Triton 3.2.0, GPU FAISS 1.8.0 and NumPy), run the following CPU tests. They hide CUDA and exercise the original scoring, rounding, cut and ordering routines.

    python3 -B review/cpu.py

## Implementation and benchmarks

- anchork/twinflat contains the r9 search implementation. See core.py for directed cuts, _fused.py for the scan, tdtr.py for rebuilding, and canonical.py for exact escalation.
- anchork/tieemu contains the CUDA selectors. The calibration hooks and probes are in addon and probes. The measured engine fingerprint is 086f766fb0d148d7. The Zenodo snapshot is 3d47f7e13cefcd83. This GitHub release removes two implementation comments and updates the corresponding source pins. Its fingerprint is b1bb50a5adea1ad8. Probe pins reflect the updated paths. The scoring and selector algorithms are unchanged.
- run/historical contains path-adapted research drivers for provenance. They depend on the original workspace, including external loaders and data. Do not launch them as standalone commands.
- run/benchmark.py is a new single-GPU smoke harness. It accepts two float32 NPY matrices, uses one cold call, seven warm-ups and seven timed calls and saves the final scores and IDs. Run each mode in a fresh process on an allocated idle GPU. Use --metric l2 for byte-valued integer L2. The output paths must be new.

    python3 run/benchmark.py base.npy queries.npy --mode faiss --output faiss.npz
    python3 run/benchmark.py base.npy queries.npy --mode compatible --compare faiss.npz --output compatible.npz
    python3 run/benchmark.py base.npy queries.npy --mode canonical --output canonical.npz

The archive supports offline replay and excludes the four platform-specific native libraries. Rebuilding native libraries for distribution still requires compatible CUDA 12.4 tools, the included FAISS headers and GCC. The three CUDA build scripts accept CUDA_HOME. A clean native build was tested on Linux with GCC 11.4 and CUDA 12.4.131 for H200.

## Paths

The engine finds its modules relative to its own files. Probe output defaults to results under the current directory. Set ANCHORK_RESULTS for a different location. Set NVDISASM or put nvdisasm on PATH. Historical drivers and the standalone fused probe CLI require ANCHORK_WORKSPACE pointing to the original workspace root containing code, data and results. The offline review needs none of these variables. Extraction checks the original harness files in that workspace against job metadata.

See the [job-level trace](TRACE.md) for five examples of rounding at final precision.

## Local GPU build

On Linux with CUDA_HOME pointing to CUDA 12.4, run bash run/build_local.sh in a clean extraction. The target defaults to SM90. The build uses up to nine concurrent compiler processes. It creates build/local with separate local fingerprints for the four compiled libraries and records their SHA-256 hashes. Local fingerprints check subsequent integrity only. They do not establish byte identity with the historical binaries.

On an allocated H200 with the Python dependencies above, run both checks from the project root after the build.

    python3 review/gpu_smoke.py
    python3 review/selector_test.py

The second check calls the native selectors directly on two tiles with duplicate vectors. It compares scores and IDs byte for byte with GPU FAISS 1.8.0 for inner product and integer squared L2 at K = 2, 10 and 100. These single-GPU tests check correctness. The distributed results in the paper come from the archived runs.

For local benchmark commands use build/local/run/benchmark.py in place of run/benchmark.py.

## License

Copyright (c) 2026 Kukkala Melchi Aaron Zedek. AnchorK is distributed under the [MIT License](LICENSE). See [NOTICE](NOTICE) and the [FAISS license](anchork/tieemu/faiss_v1.8.0/LICENSE) for third-party material.

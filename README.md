# AnchorK

AnchorK is an exact flat nearest-neighbour search for GPUs. It scores with fp16 tensor cores and still returns the
exact output bytes of FAISS 1.8.0 `GpuIndexFlatIP` / `GpuIndexFlatL2` (fp32 storage, TF32 off): the same fp32 score
bits, the same identifiers and the same order among equal scores. Results are byte-identical to FAISS 1.8.0, and they
stay so when the work is split across GPUs and nodes.

How it works, in short:
1. **Certified filter.** Scores are computed in fp16 on tensor cores with a per-row bound on the rounding error
   (a-posteriori, `anchork/bounds.py`). Every column that can reach the exact top K, and every column tied with the
   K-th, is kept. Hardware probes (`anchork/calib/`) check at index build time, and for each new GEMM shape at call
   time, that the GPU's accumulator satisfies the assumption the bound relies on; otherwise the index answers with
   FAISS.
2. **Exact re-scoring.** Candidates are re-scored with FAISS's own arithmetic (the same SGEMM shapes, or a calibrated
   FMA chain), so every returned score has FAISS's bits.
3. **Tile-decomposed tie resolution (TDTR).** Rows whose answer depends on FAISS's tie order are rebuilt from FAISS's
   per-tile lists, computed only for the (row, tile) pairs that can matter, and merged with FAISS's own selection
   code (`anchork/tieemu/`, built from the verbatim FAISS 1.8.0 headers). The proof is in
   `anchork/docs/TDTR_PROOF.md`.
4. **CUDA-graph first pass** for batches of up to 4,096 queries, and **multi-GPU / multi-node tile distribution**
   (one worker process per GPU; tile-aligned partitions keep the single-GPU bytes).

## Layout

    anchork/            the library (drop-in for faiss.IndexFlatIP / IndexFlatL2 + index_cpu_to_all_gpus)
      calib/            hardware probes of the accumulation assumption (installed into calibrate() at import)
      tieemu/           FAISS 1.8.0 k-selection on certified scores (CUDA; FAISS headers in tieemu/faiss_v1.8.0, MIT)
      theory/           worst-case error budget (BOUND = "theory")
      docs/             TDTR correctness argument, notes on the L2 path
    experiments/        one folder per evaluation section, each with a README naming its table / figure and command
    figures/            plotting scripts for the paper figures (read results/, write figures/out/)
    tests/              CPU import checks and a one-GPU synthetic smoke test
    data/               dataset download / preparation scripts
    build.sh            builds the three CUDA libraries

## Quick start

    pip install -r requirements.txt            # see REPRODUCE.md for the exact environment
    bash build.sh                              # nvcc 12.x; CUDA_HOME, CUDA_ARCH=90 (H100/H200) by default
    python tests/test_cpu.py                   # no GPU needed
    python tests/smoke_test.py                 # one GPU, synthetic data: AnchorK vs FAISS bytes, K = 1, 10, 100

    import anchork as faiss                    # everything else is re-exported from faiss
    index = faiss.index_cpu_to_all_gpus(faiss.IndexFlatIP(d))
    index.add(x)                               # float32 (n, d)
    D, I = index.search(q, k)                  # == FAISS 1.8.0 GpuIndexFlatIP's (D, I), bit for bit

Settings are module attributes (`anchork.TIE_ORDER`, `anchork.AUTO_DISPATCH`, ...; documented in
`anchork/__init__.py`). Environment overrides: `ANCHORK_TIE_ORDER`, `ANCHORK_EMULATE`, `ANCHORK_AUTO_DISPATCH`,
`ANCHORK_TDTR`, `ANCHORK_REPLICA_MODE`, `ANCHORK_VERIFY_EVERY`, `ANCHORK_LOG`. `index.last_stats` reports per call
which path answered each row.

## Reproducing the paper

See REPRODUCE.md (hardware, software, data, commands per table and figure, expected run times).

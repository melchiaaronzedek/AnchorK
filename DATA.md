# Measurement sources

The audit compares archived measurements with the values printed in the PDP 2027 paper. Two speedups appear in the paragraph about eight GPUs. The remaining 220 values appear in tables.

## Recorded measurements

Each measurements.json record contains a table, workload, K-indexed repetitions, auxiliary baselines and expected printed strings. Job identifiers link the aggregate timings back to the private experiment archive. Take each role’s median across three jobs, then divide the baseline median by the AnchorK median.

- IV and V use r4/runs/time9_breadth and time9_byk plus certex_r6/runs/canon9_br and canon9_byk. Each mode has pairs of AnchorK and FAISS times in milliseconds. Extraction checks compatible all_ok and canonical contract status. IV uses stored cuVS and PyTorch fp32 times from summ9.py and cuVS fp16 times from summary_229883, taking the fastest of three re-rank configurations. These baselines are already summarized. The eight K=10 gains span 3.03–20.8× and 13.8–32.4× respectively.
- VI uses multinode role JSON files in seconds, ordered AnchorK, matched FAISS, sharded FAISS. The actual harness fingerprints identify best1b_v22 and best1b_v22n. Extraction checks seven compatible calls against matched FAISS and six canonical repeats against the first call. Repeatability alone does not establish oracle correctness.
- Extra rows include DataComp jobs 306912, 306915 and 306917. At K=10 and 100, 1,248 and 10,000 queries take the tie path.
- VII uses paired columns in ablations.json. Tensor cores use 304610. CUDA graph uses the final three warm timings per mode in profile 304609. Batched rebuilding uses the first 2,048-row probe in 304607. The emulator uses the timed median and rejected FAISS route time from 305315, 305318 and 305741 (v21). This compares a timed path with a tuning measurement. Tie order uses paired roles in 307329–331. Stress counts use 304612. Exchange uses 307354, 307372 and 307390, extrapolating bytes from 373 tied rows to 10,000 at fixed bytes per row.
- Figure 4 uses phase jobs 304608 and 304609, cr_v12’s phases_2node.json and scaling jobs 305832, 305843, 305844 and 305853. figure.json stores phase rows, tied counts and scaling medians. The original plot code renders these aggregates. The two-node phase breakdown is taken from the paper’s intermediate file.

## Coverage

The batched rebuilding ratio comes from 118.715627 and 708.479729 ms. Dividing before rounding gives 5.967873. See [job-level findings](TRACE.md) for the effect of intermediate rounding. The audit covers 220 table values and two prose gains. Other prose, selector sanitizer results, energy, auxiliary hardware and the proof are outside this replay.

## Release provenance

AnchorK 1.2.1 includes the same paper measurements and replay inputs as the [original PDP archive](https://doi.org/10.5281/zenodo.25809257). The [scaling tests](docs/scaling.md) measure the newer Python API. The author-only extractor checks the pre-DOI cr_v14 PDF and source hashes. The DOI insertion changed those files after extraction. The public replay needs neither the manuscript nor the original workspace.

## Local provenance

From a disposable local checkout, run python3 review/extract.py /path/to/paper and python3 review/extract_figure.py /path/to/paper with the original code, results and pdp27 directories present. These author tools regenerate the reference JSON files. Compare checksums before accepting any change. No raw datasets are bundled.

## Engine versions

The measured engine fingerprint is `086f766fb0d148d7`. The original Zenodo source has fingerprint `3d47f7e13cefcd83` after path changes. GitHub v1.0.0 has fingerprint `b1bb50a5adea1ad8` after comment and checksum updates. Versions 1.1.1 through 1.2.1 share the engine fingerprint `9a90bac8811e53d5`. CUDA graphs now capture on streams assigned to the shard’s GPU. The scoring and selection algorithms are unchanged. Local builds record library hashes in `build/local/native.sha256` to detect subsequent changes to those files.

The drivers in `run/historical` and the fused probe CLI require the original loaders and experiment data. They use `ANCHORK_WORKSPACE` for the workspace root, `ANCHORK_RESULTS` for output and `NVDISASM` for the disassembler. The public examples and table checks run without these settings.

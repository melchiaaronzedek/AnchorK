# Reproducing the evaluation

## Hardware
- Paper runs: NVIDIA H200 (141 GB, sm_90), 8 GPUs per node, NVLink inside a node; nodes connected by
  InfiniBand NDR (GPUDirect RDMA) for the multi-node runs. Host RAM: up to 600 GB per node for the 100M / 1B runs.
- Minimum to check the claim: one Hopper GPU (H100 / H200). The fused kernels use TMA (sm_90); on other GPUs the
  hardware probes route the top-k pass to the cuBLAS path (`FUSED_FALLBACK`), and outputs remain FAISS's bytes.
- Disk: Deep 100M 38 GB, Deep1B 384 GB, BIGANN 1B 128 GB, T2I 50M 40 GB, LAION 50 GB, DataComp 26 GB.

## Software
- Python 3.11, torch 2.6.0 (CUDA 12.4 build), triton 3.2.0, faiss-gpu 1.8.0 (the reference), numpy 1.26.
- nvcc 12.x to build `anchork/libtdtr.so`, `anchork/tieemu/libtieemu.so`, `anchork/tieemu/libtieemu_l2.so`:
  `bash build.sh` (`CUDA_HOME`, `CUDA_ARCH`, default 90). Without the libraries the package still runs and stays
  exact; tie rows are then answered by FAISS (slower).
- Optional: cuVS 26.10 (+ cupy, rmm) for the cuVS baseline, in its own environment (`CPY=` in the scripts);
  transformers + Pillow for the Food-101 embeddings; pyarrow; pynvml.
- Settings used everywhere: TF32 off (`torch.backends.cuda.matmul.allow_tf32 = False`), FAISS with fp32 storage.

## Paths
    export ANCHORK_DATA=/path/to/data          # datasets (layout below)
    export ANCHORK_RESULTS=/path/to/results    # result JSON (default <repo>/results)
    export ANCHORK_SCRATCH=/path/to/scratch    # reference arrays and neighbour lists, up to ~60 GB
    export PY=python CPY=/path/to/cuvs/python   # interpreters used by the shell scripts

## Data (all public)
    $ANCHORK_DATA/deep1b/base.<N>.fbin, query.public.10K.fbin      Deep1B (big-ann-benchmarks, Yandex DEEP)
    $ANCHORK_DATA/bigann/base.<N>.u8bin, query.public.10K.u8bin     BIGANN / SIFT1B (big-ann-benchmarks)
    $ANCHORK_DATA/t2i/base.<N>.fbin, query.public.100K.fbin         Yandex Text-to-Image (big-ann-benchmarks)
    $ANCHORK_DATA/laion/img_emb/img_emb_{0..49}.npy, text_emb/text_emb_{0,1}.npy   LAION-400M CLIP ViT-B/32
    $ANCHORK_DATA/datacomp/base.b32_img.fbin, query.b32_txt.100K.fbin            DataComp-small CLIP ViT-B/32
    $ANCHORK_DATA/food101/food-101/images/...                        Food-101 (ETH Zurich; optional, not in the paper)
    $ANCHORK_DATA/models/dinov2_base                                 facebook/dinov2-base (Hugging Face; optional, for Food-101)
A base file may be any prefix of the published base (header n rewritten); the loader picks the smallest file with
enough rows. Download helpers: `data/download_public.sh DATA {deep|bigann|t2i|laion}` (set `CROP=100000000` to fetch
a 100M-row prefix), `data/download_datacomp.sh RAW` then `python data/prepare_datacomp.py RAW` (shard order in
`data/datacomp_shards.txt`), Food-101 from https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/.
Deep 100M runs with 10^5 queries use the public 10,000 queries followed by base rows 100,000,000.. of the 1B base.

## Commands and expected run times (one H200 unless noted)
| paper item | command | time |
|---|---|---|
| smoke test | `python tests/smoke_test.py` | ~5 min |
| one-GPU table (Table IV) | `experiments/one_gpu/native_grid.sh <8 cells>` (README there) | ~3 h |
| Fig. 4, kernel ladder | `experiments/one_gpu/run_ladder.sh` | ~1 h |
| premise (H3): batch height and row position | `experiments/batch_height/run.sh` (README there, runs in `recorded/`) | ~10 min |
| break-even and start-up numbers | `experiments/startup/cold_grid.sh` x 3 datasets | ~1 h |
| deduplication numbers | `experiments/dedup/run_dedup.sh` (1 GPU), `dedup_multi.sh` (2, 4 GPUs) | ~1.6 h + ~1.5 h |
| scaling and energy numbers | `experiments/scaling/scale.sh` for G = 1, 2, 4, 8 | ~1.5 h (G = 1), less for larger G |
| search-time table across GPUs and nodes (Table III), unequal shares, distributed canonical arm | `experiments/two_node/run_two_node.sh` (2 x 4 GPUs, also 1 x 8 and 3 x 4 for Deep1B), Deep1B and BIGANN 1B; DataComp 12.8M on 1 x 8 (README there) | ~3-5 h each (DataComp minutes) |
| Figs. 1-4 | `cd figures; python make_{cases,pipeline,kernels,ladder}.py` (figures/README.md) | seconds |
Times include data loading, FAISS baselines and per-call byte checks. FAISS dominates most of them (e.g. the 1-GPU
deduplication job takes ~75 min with FAISS and ~23 min with AnchorK).

## Settings behind the search-time table (`experiments/two_node`; the script applies them)
All runs: 8 warm calls, 7 timed calls, 10^4 queries. faissb and anchorkb run K <= 100 and K = 1000 as separate processes.
| dataset | K | faissb (matched FAISS) | anchorkb (AnchorK) | `BF_ROTATE_GPUS` |
|---|---|---|---|---|
| Deep1B | <= 100 | | | 0 |
| Deep1B | 1000 | `--qchunk 2048` | | 1 on 1 x 8, otherwise 0 |
| BIGANN 1B | <= 100 | | `--l2_emu 1 --tie_skip 0.9` | 1 |
| BIGANN 1B | 1000 | `--qchunk 2048` | `--l2_emu 2 --tie_skip 0.9 --tie_chunk 1024` | 1 |
| DataComp 12.8M (1 x 8) | <= 100 | | | 0 |
| DataComp 12.8M (1 x 8) | 1000 | | `--tie_skip 0.9` | 0 |

Deep1B K = 1000 uses these settings on each of 1 x 8, 2 x 4 and 3 x 4: matched FAISS at 2,048 rows per call, AnchorK with
its default settings.

Unequal shares and the canonical arm (1 x 8, no other flags; bytes checks in the README there):
| arm | dataset | K | `--tile_split` | `BF_ROTATE_GPUS` |
|---|---|---|---|---|
| anchorkb, unequal | Deep1B | 10, 100 | `0.18,0.07,0.14,0.11,0.18,0.07,0.14,0.11` | 1 |
| anchorkb, unequal | BIGANN 1B | 10, 100 | `0.15,0.08,0.14,0.13,0.15,0.08,0.14,0.13` | 1 |
| anchorkb, unequal | DataComp 12.8M | 10, 100, 1000 | `0.30,0.05,0.15,0.05,0.20,0.05,0.15,0.05` | 0 |
| anchorkc (canonical) | Deep1B | 10, 100, 1000 | | 0 |
| anchorkc (canonical) | DataComp 12.8M | 10, 100, 1000 | | 0 |

## What to check
Every result JSON records, per timed call, whether AnchorK's output equals the reference bytes (`contract_ok`,
`byte_identical_calls`, `rows_differing`, `vs_*`). The library never trades exactness for speed: rows it cannot certify
are answered by FAISS itself (`last_stats["rows_by_path"]`, `faiss_rows_by_reason`).

## Notes
- `experiments/food101` is optional and not in the paper. It stays because its `search.py` is the general self-join
  used by the Fig. 1 note below and by `experiments/dedup/analyze_2m.py`.
- The first call of each (shape, K) compiles Triton kernels and runs the hardware probes; set `TRITON_CACHE_DIR` to a
  persistent directory to reuse compiled kernels across processes (the break-even figure uses a warm cache).
- The ladder figure's stages are configurations of this build (`anchork_s1`, `anchork_s2`, `anchork` in
  `experiments/one_gpu/role.py`): the unfused cuBLAS scan, then the fused scan, then the CUDA-graph pass and batched
  tie repair. All three are exact.
- Fig. 1 (`figures/make_cases.py`) draws a hand-picked record of two queries (`results/cases/cases.json` and
  thumbnails of the public DataComp images, which are third-party content and are not redistributed). The tie it
  shows can be found with `experiments/food101/search.py --data datacomp` and the FAISS / PyTorch outputs.

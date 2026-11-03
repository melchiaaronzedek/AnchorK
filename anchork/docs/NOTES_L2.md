# FAISS 1.8.0 GpuIndexFlatL2: what it computes, exactly

Source: FAISS 1.8.0 (`faiss/gpu/`). Binary: the conda build loaded by the `faiss` Python module
(`libfaiss_avx512.so`). It ships cubins for sm_60..sm_86 and PTX for compute_80 only, so on the H200 (sm_90) the
driver (550.90.07) JIT-compiles FAISS's own kernels (norms, k-select, broadcast sum) from that PTX. The GEMM is
cuBLAS 11.11 (native sm_90 SASS). The statements below were checked against the PTX of that binary and by bit
comparison with FAISS's output (numbers below).

## Call path
`GpuIndexFlat::searchImpl_` -> `FlatIndex::query(..., exactDistance = true)` -> `bfKnnOnDevice` -> `runL2Distance` =
`runDistance<float>(computeL2 = true, ..., centroidNorms = &norms_, ..., ignoreOutDistances = false)`
(impl/Distance.cu). `GpuIndex::search` pages host queries of >= 256 MiB (each page is one such call);
`IndexReplicas` splits the queries into ceil(n / #GPUs) rows per GPU. Both are as for IP (anchork reproduces them).

## Norms (impl/L2Norm.cu, `runL2Norm(..., normSquared = true)`)
* `||x||^2` of the index: computed in `FlatIndex::add` over **all** stored rows after every add (`norms_`, cached).
  `||q||^2`: computed per call over the call's query rows. bfKnn without cached norms computes `||x||^2` the same way.
* Row-major kernel `l2NormRowMajor<float, float4, RowTileSize = 8, true>` when the rows can be read as float4
  (d % 4 == 0); else `l2NormRowMajor<float, float, 8, true>`. One block of
  `T = min(roundUp(d/4 or d, 32), maxThreads = 1024)` threads handles 8 rows.
* Per thread (PTX, float4 path): for each float4 group j = t, t + T, ... of the row
  `u = fma(w, w, fma(z, z, fma(x, x, y*y)))` (`mul.f32` then three `fma.rn.f32`: the front end contracted
  `x*x + y*y + z*z + w*w` this way) and `acc = acc + u` (`add.f32`, acc starts at 0).
  Scalar path (d % 4 != 0): `acc = fma(x_j, x_j, acc)` over j = t, t + T, ...
* Reduction: `warpReduceAllSum` = butterfly `a_l += a_{l ^ m}` for m = 16, 8, 4, 2, 1 (`shfl.sync.bfly`, `add.f32`);
  lane 0 of every warp writes shared memory; warp 0 loads `lane < numWarps ? smem[lane] : 0` and runs the same
  butterfly. fp32 throughout, no fp64, round to nearest.
* The `lastRowTile` branch (the last block, always taken by the last 8 or fewer rows of a call) has the same
  instruction sequence, so the bits of a row's norm do not depend on its position or on the batch.
* Emulator: `anchork/l2arith.py faiss_sqnorms` (Triton FMA kernel for the per-thread values, torch fp32 adds for the
  two butterflies). Read back from FAISS itself (2048-row indexes searched with the zero query return
  `D = ||x||^2`; a one-row zero index returns `D = ||q||^2`, for nq = 512, 517, 1): **bit-equal on 32,768 index rows
  and 1,030 query rows for each of 20 data sets (d = 96, 128, 200, 512, 960)**. Rejected: sequential FMA chain
  (0.03-0.25 bit-equal on float data), sequential mul+add, float4 groups summed sequentially (0.14-0.43),
  torch `(x*x).sum(1)` (0.56-0.69), fp64 rounded once (0.62-0.71). (Integer data with exact sums agree under every
  order, as expected.)

## Distances (impl/Distance.cu, L2Select.cu, BroadcastSum.cu)
* GEMM: `runMatrixMult(distanceBuf, ..., alpha = -2.0f, beta = 0.0f)`, same cuBLAS SGEMM shapes as IP (512-row query
  tiles x 262,144-column tiles on a > 8 GB GPU; 1024 rows if d <= 32). Full tiles: `p = -2 s`, s = the sequential FMA
  chain (as for IP); multiplying by -2 is exact.
* k-select with the norms fused in (`runL2SelectMin`), on the tile:
  key `g = fl(||x||^2 + p)` (`Math<float>::add`, PTX `add.f32`, no fusion possible: no product).
  - k = 1: `l2SelectMin1<float, 8 rows, 256 threads>`: per thread strict `<` over columns t, t + 256, ... and a
    block reduction with `Min<Pair<float, idx_t>>` (lexicographic: smaller key, then smaller index) -> the
    lexicographic minimum (g, column) of the tile. No tie ambiguity.
  - k > 1: `l2SelectMinK<int, float, WQ, TQ, 128>` = `BlockSelect<float, int, Dir = false, Comparator<float>>`,
    initK = FLT_MAX, buckets (WQ, TQ) = (32, 2), (64, 3), (128, 3), (256, 4), (512, 8), (1024, 8), (2048, 8 with 64
    threads), int32 tile-local indices (the index type does not enter any comparison). The k smallest keys, ascending;
    equal keys in the order the merge networks leave them.
* `runSumAlongRows(||q||^2, out, zeroClamp = true)` on the k selected values (the final output with one column
  tile, the tile's k-slot of the intermediate buffer otherwise): `D = fl(g + ||q||^2)` (`add.f32`), then
  `D < 0 ? 0 : D` (`setp.lt.f32`, `selp.f32`): -0.0 and NaN pass unchanged. Also applied to unfilled slots
  (FLT_MAX + ||q||^2).
* Several column tiles (N > 262,144): per tile the above (selection by g, then + ||q||^2 and clamp), then
  `runIncrementIndex` (index += tile * tileCols) and `runBlockSelectPair(dir = false)` =
  `blockSelectPair<float, idx_t, false, WQ, TQ, 128>` over the nTiles * k clamped D values (k = 1:
  `BlockSelect<.., 1, 1, 128>`: thread t % 128 keeps the first of its equal minima, warps reduce lexicographically
  (D, global index), thread 0 keeps the first warp holding the minimum).
* So the order of additions is `(||x||^2 + (-2 q.x)) + ||q||^2`, clamped once at the end; selection inside a tile is
  on `||x||^2 - 2 q.x` (before ||q||^2 and before the clamp); across tiles on the clamped D.
* Bit check (D of GpuIndexFlatL2, top-2048 of 512 query rows = 1,048,576 pairs per run, N = 262,144 (one tile) and
  524,288 (two tiles), 20 data sets: Gaussian, uniform[0,1), integers 0..255, clustered for d = 96, 128, 200, 512;
  Deep (96), SIFT raw (128), GIST raw (960), DataComp (512); queries include near and exact copies of index rows so
  the clamp is exercised): hypothesis A `max(0, fl(fl(Xn + fl(-2 s)) + Qn))` with emulated norms and the FMA chain:
  **41,943,040 / 41,943,040 pairs bit-equal (40 runs, every run 1.000000)**. Rejected (fraction bit-equal per run):
  `(Qn + Xn) - 2s` (0.50-0.93), `Xn + (Qn - 2s)` (0.958-1.0: below 1 on 18 of the 20 data sets), A with an fp64
  dot (0.08-0.81), A with torch norms (0.45-0.92), fp64 `||q - x||^2` (0.015-0.76), A without the clamp (0.992-1.0:
  fails on the clamped pairs, up to 8,503 per run on DataComp).
* Not the chain (as for IP): a 1-row call (gemv) and a narrow last column tile at d = 512 / 960 (split-K); d = 96,
  128, 200 narrow tiles were the chain. AnchorK's calibrate() detects these per index and delegates.

## What AnchorK L2 does with it (anchork/l2.py)
* Copies: fp32 index, fp16 index, FAISS's Xn bits (emulated once per build), a GpuIndexFlatL2 replica for
  delegated rows when it fits (else bfKnn on the fp32 copy).
* Bound (bounds.l2_terms): with E_ip >= |v - s| (v the fp16 tensor-core dot, fp32 accumulation), u = 2^-24,
  gam = gamma_{d+4}(u), norms inflated by (1 + gam):
  `E_g = 2 E_ip (1+u) + 2u (X^2 + 2QX)(1+gam) >= |g^ - g|`,  g^ = fl(Xn + (-2) v);
  `E_D = E_g + u (Q+X)^2 (1+gam)(1+u) >= |D - max(0, g^ + Qn)|`.
* Min-certificate: tau = k-th smallest block minimum of g^ (blocks of CH columns, k distinct items),
  T = max(0, tau + Qn) (fp64); keep g^ <= T + 2 E_D - Qn (rounded up to fp32). This contains every item with
  D <= D_k, so FAISS's answer and every item tied with its k-th.
* Re-score: chain s, g, D exactly as above (calibrate() checks the bits on the actual index, per GPU).
* Determinacy: one tile -> distinct g over the first k + 1 (k = 1 always determinate); several tiles -> distinct D
  over the first k + 1 (k = 1: blockSelectPair's rule applied to the per-tile lexicographic minima). Else FAISS
  (replica) or TieEmu-L2 (tieemu/tieemu_l2.cu: FAISS's BlockSelect / blockSelectPair with Dir = false from the
  unmodified headers, keys g^ refined to g where compared within E_g; k = 1 tiles from the lexicographic minimum).

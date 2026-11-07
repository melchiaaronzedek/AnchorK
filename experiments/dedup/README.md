# Deduplication (DataComp 12.8M)

Produces the deduplication numbers of the evaluation and the headline table: complete job time (index construction, calibration, kernel
compilation and all 782 search calls, K = 100) on 1, 2 and 4 GPUs, and the check that every run drops the same images.

    bash run_dedup.sh                                     # 1 GPU: AnchorK and FAISS, hashes, keep/drop at t = 0.9
    GS="2 4" CUDA_VISIBLE_DEVICES=0,1,2,3 bash dedup_multi.sh

Optional analyses of the 2M-row prefix (not in the paper): run `../food101/search.py --data datacomp --n 2000000`
with methods faiss, faiss2, torch, cuvs and anchork, then `python analyze_2m.py` (AnchorK vs FAISS) and
`python scan_dedup_flips.py` (keep/drop swaps under FAISS on two GPUs, cuVS and PyTorch; needs the DataComp parquet
metadata).

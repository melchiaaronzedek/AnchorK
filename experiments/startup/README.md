# Start-up cost and break-even

Produces the start-up and break-even numbers of the evaluation: index construction with calibration
and hardware probes, the first (cold) call, and the amortised per-call time, for FAISS and AnchorK in fresh processes.

    DATA=deep METRIC=ip N=10000000 QS=512 KS=10 bash cold_grid.sh
    DATA=datacomp METRIC=ip N=12800000 QS=512 KS=10 bash cold_grid.sh
    DATA=bigann METRIC=l2 N=10000000 QS=512 KS=10 bash cold_grid.sh

Each (nq, K) runs in both orders; the break-even numbers use the `rev` order (AnchorK first, then FAISS) with a warm Triton
kernel cache (`TRITON_CACHE_DIR` kept between runs). `compare_cold.py` checks all 16 outputs of each role against
FAISS's first call.

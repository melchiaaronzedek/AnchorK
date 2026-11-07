# Scaling in one node

Produces the replica-scaling and energy numbers of the evaluation: Deep 100M, 10^5 queries per call, K = 10 / 100 / 1000, FAISS
IndexReplicas and AnchorK (one worker process per GPU), every AnchorK output compared with FAISS's.

    for G in 1 2 4 8; do CUDA_VISIBLE_DEVICES=$(seq -s, 0 $((G-1))) bash scale.sh; done

At G = 8 the script also runs >= 30 s energy loops with NVML sampling (`sampler.py`, needs `pynvml`).
The queries beyond Deep1B's 10,000 public ones are held-out base rows 100,000,000.. (needs a base file with more than
100M rows, e.g. the full base.1B.fbin).

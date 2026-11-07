# Food-101

Optional, not in the paper (`search.py` here is also the general self-join used by the Fig. 1 note in REPRODUCE.md and
by `../dedup/analyze_2m.py`). Every one of the 101,000 photos searched against all others (top 100)
with DINOv2-base embeddings, under FAISS on 1 and 2 GPUs, PyTorch, cuVS and AnchorK.

    bash run.sh          # embeddings (once; needs transformers, Pillow and the facebook/dinov2-base weights),
                         # five self-joins (2 GPUs for faiss2), flips.py, knn.py

Results in `results/food101_selfjoin/`.

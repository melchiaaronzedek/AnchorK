# One GPU

Produces the breadth table (AnchorK vs FAISS, cuVS, PyTorch on eight collections), the reproducibility figure, the
headline single-GPU numbers and the kernel-ladder figure. Every timed AnchorK output is compared byte for byte with
FAISS 1.8.0's answer of the same cell.

- Breadth table + `make_reproducibility.py`:
  `CPY=<python with cuVS> bash native_grid.sh "deep ip 10000000" "deep ip 50000000" "deep ip 100000000" "t2i ip 50000000" "laion ip 20000000" "datacomp ip 12800000" "bigann l2 10000000" "bigann l2 50000000"`
  (results in `results/native/<cell>/`, byte checks in `check.json`).
- Kernel ladder (`make_ladder.py`): `bash run_ladder.sh` (results in `results/one_gpu/`).
- Any other cell, every K, and the canonical mode:
  `python role.py --role faiss ...` then `--role oracle` (canonical reference) and `--role anchork` / `anchork_canon`
  with the same `--data --metric --n --nq --qoff --ks --run --refdir`; `python summarize.py`.
- Per-kernel profile of one call: `python kernel_profile.py --data deep --n 10000000 --k 10 --out prof.json`.

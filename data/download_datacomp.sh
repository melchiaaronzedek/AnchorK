#!/bin/bash
# Fetch the DataComp-small shards listed in datacomp_shards.txt (about 26 x 1 GB of .npz) and extract the CLIP
# ViT-B/32 image and text embeddings. Usage: bash download_datacomp.sh RAW_DIR
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
R=${1:?RAW_DIR}; B=https://huggingface.co/datasets/mlfoundations/datacomp_small/resolve/main
mkdir -p "$R/npz" "$R/b32_img" "$R/b32_txt" "$R/parquet"
for s in $(cat "$HERE/datacomp_shards.txt"); do
  wget -q -c -O "$R/npz/$s.npz" "$B/$s.npz"
  wget -q -c -O "$R/parquet/$s.parquet" "$B/$s.parquet"
  python - "$R" "$s" <<'P'
import sys, numpy as np
R, s = sys.argv[1], sys.argv[2]
z = np.load(f"{R}/npz/{s}.npz")
np.save(f"{R}/b32_img/{s}.npy", z["b32_img"]); np.save(f"{R}/b32_txt/{s}.npy", z["b32_txt"])
P
done

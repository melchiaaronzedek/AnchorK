#!/bin/bash
# Public vector collections (big-ann-benchmarks / LAION). Usage: bash download_public.sh DATA_DIR [deep|bigann|t2i|laion]
# Base files are large (Deep1B 384 GB, BIGANN 1B 128 GB, T2I 1B 800 GB). The experiments read any prefix crop
# base.<N>.fbin / .u8bin (int32 n, int32 d header); set CROP (rows) to download only a prefix and rewrite the header.
set -e
D=${1:?DATA_DIR}; WHAT=${2:-deep}
Y=https://storage.yandexcloud.net/yandex-research/ann-datasets
F=https://dl.fbaipublicfiles.com/billion-scale-ann-benchmarks
get() {   # url out_file bytes_per_row header_d
  local url=$1 out=$2 bpr=$3
  if [ -n "$CROP" ]; then
    curl -sSL -r 0-$((8 + CROP * bpr - 1)) -o "$out" "$url"
    python - "$out" "$CROP" <<'P'
import sys, numpy as np
f, n = sys.argv[1], int(sys.argv[2])
with open(f, "r+b") as h: h.write(np.array([n], np.int32).tobytes())
P
  else
    curl -sSL -o "$out" "$url"
  fi
}
case $WHAT in
  deep)   mkdir -p "$D/deep1b";  get $Y/DEEP/base.1B.fbin "$D/deep1b/base.${CROP:-1B}.fbin" 384
          curl -sSL -o "$D/deep1b/query.public.10K.fbin" $Y/DEEP/query.public.10K.fbin;;
  bigann) mkdir -p "$D/bigann";  get $F/bigann/base.1B.u8bin "$D/bigann/base.${CROP:-1B}.u8bin" 128
          curl -sSL -o "$D/bigann/query.public.10K.u8bin" $F/bigann/query.public.10K.u8bin;;
  t2i)    mkdir -p "$D/t2i";     get $Y/T2I/base.1B.fbin "$D/t2i/base.${CROP:-1B}.fbin" 800
          curl -sSL -o "$D/t2i/query.public.100K.fbin" $Y/T2I/query.public.100K.fbin;;
  laion)  L=https://deploy.laion.ai/8f83b608504d46bb81708ec86e912220/embeddings
          mkdir -p "$D/laion/img_emb" "$D/laion/text_emb"
          for i in $(seq 0 49); do wget -q -c -O "$D/laion/img_emb/img_emb_$i.npy" $L/img_emb/img_emb_$i.npy; done
          for i in 0 1; do wget -q -c -O "$D/laion/text_emb/text_emb_$i.npy" $L/text_emb/text_emb_$i.npy; done;;
esac

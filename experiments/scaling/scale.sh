#!/bin/bash
# Replica scaling on one node: Deep 100M, 1e5 queries per call, K = 10 / 100 / 1000, G = the visible GPUs.
# FAISS IndexReplicas first (writes the reference), then AnchorK (every timed output compared with it).
# NVML energy loops (>= 30 s) at G = 8. Run once per G, e.g. CUDA_VISIBLE_DEVICES=0,1 bash scale.sh
HERE=$(cd "$(dirname "$0")" && pwd)
PY=${PY:-python}
RES=${ANCHORK_RESULTS:-$HERE/../../results}; SCR=${ANCHORK_SCRATCH:-$HERE/../../scratch}
G=$(echo ${CUDA_VISIBLE_DEVICES:-0} | tr ',' '\n' | wc -l)
EN=0; [ "$G" -eq 8 ] && EN=30
OUT=$RES/scaling/deep_G$G; REF=$SCR/scaling_ref_G$G
mkdir -p "$OUT" "$REF"
C="100000:10,100000:100,100000:1000"
# one persistent Triton kernel cache; with G > 1 it is filled first by ONE process (G worker processes would
# otherwise compile into an empty cache concurrently). The warm-up run is not a measurement.
export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-$SCR/triton_cache}; mkdir -p "$TRITON_CACHE_DIR"
if [ "$G" -gt 1 ]; then
  for m in faiss_rep anchork; do
    CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES%%,*} $PY -u "$HERE/scale.py" --method $m --dataset deep --n 100000000 \
      --cells $C --reps 1 --refdir "$REF/warm" --tag warm --out "$OUT/warmup_$m.json"
  done
  echo "== warm-up done"
fi
for m in faiss_rep anchork; do
  $PY -u "$HERE/scale.py" --method $m --dataset deep --n 100000000 --cells $C --energy $EN --refdir "$REF" \
    --tag "G$G" --out "$OUT/strong_rep_$m.json"
  echo "== $m exit $?"
done
rm -rf "$REF"

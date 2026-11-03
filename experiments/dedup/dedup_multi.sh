#!/bin/bash
# Multi-GPU dedup: G concurrent processes, one per GPU, each a contiguous share of the query batches; job time = the
# slowest part's build + calls. Then keep / drop and hashes over the concatenated parts.
#   GS="2 4" CUDA_VISIBLE_DEVICES=0,1,2,3 bash dedup_multi.sh
HERE=$(cd "$(dirname "$0")" && pwd)
PY=${PY:-python}
RES=${ANCHORK_RESULTS:-$HERE/../../results}; SCR=${ANCHORK_SCRATCH:-$HERE/../../scratch}
OUT=$RES/dedup/multi; mkdir -p "$OUT"
IFS=, read -ra GPUS <<< "${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
for G in ${GS:-2 4}; do for m in anchork faiss; do
  t0=$(date +%s.%N)
  for ((p=0; p<G; p++)); do
    CUDA_VISIBLE_DEVICES=${GPUS[$p]} timeout 150m $PY -u "$HERE/dedup.py" --method $m --part $p --parts $G \
      --out "$OUT/G$G" > "$OUT/G${G}_${m}_p$p.log" 2>&1 &
  done
  wait
  echo "== G=$G $m wall $(echo "$(date +%s.%N) - $t0" | bc) s"; tail -1 "$OUT"/G${G}_${m}_p*.log
  dirs=""; for ((p=0; p<G; p++)); do dirs="$dirs $SCR/dedup/datacomp_12800000_0_${m}_p${p}of$G"; done
  $PY "$HERE/keepdrop.py" 0.9 $dirs > "$OUT/keepdrop_G${G}_$m.json"; cat "$OUT/keepdrop_G${G}_$m.json"
  rm -rf $dirs
done; done

#!/bin/bash
# Food-101 (optional, not in the paper): embeddings (once), self-joins with every method, then the flip and kNN analyses.
# Needs 2 GPUs (faiss2). Env: PY (torch + faiss), CPY (cuVS environment), EPY (transformers + Pillow; default PY).
HERE=$(cd "$(dirname "$0")" && pwd)
PY=${PY:-python}; CPY=${CPY:-$PY}; EPY=${EPY:-$PY}
DATA=${ANCHORK_DATA:-$HERE/../../data}
[ -f "$DATA/food101/derived/base.dinov2b.fbin" ] || $EPY -u "$HERE/embed.py" || exit 1
for m in faiss faiss2 torch anchork; do $PY -u "$HERE/search.py" --method $m; done
$CPY -u "$HERE/search.py" --method cuvs
$PY "$HERE/flips.py"
$PY "$HERE/knn.py"

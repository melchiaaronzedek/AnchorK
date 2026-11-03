#!/bin/bash
# Breadth table and reproducibility figure: one fresh process per role (FAISS first), for each dataset spec
# "data metric n", 512 queries at offset 5632, K = 10; then compare_native.py.
#   bash native_grid.sh "deep ip 10000000" "deep ip 50000000" "deep ip 100000000" "t2i ip 50000000" \
#        "laion ip 20000000" "datacomp ip 12800000" "bigann l2 10000000" "bigann l2 50000000"
# Env: PY (python with torch/faiss), CPY (python with cuVS; default PY), ROLES (default "faiss anchork torch cuvs").
HERE=$(cd "$(dirname "$0")" && pwd)
PY=${PY:-python}; CPY=${CPY:-$PY}
RES=${ANCHORK_RESULTS:-$HERE/../../results}
for spec in "$@"; do
  set -- $spec; DATA=$1; METRIC=$2; N=$3
  RUN=$RES/native/${DATA}_${METRIC}_n${N}_q512_k10; mkdir -p "$RUN"
  for role in ${ROLES:-faiss anchork torch cuvs}; do
    py=$PY; case $role in cuvs*) py=$CPY;; esac
    timeout 40m $py -u "$HERE/native.py" --role $role --data $DATA --metric $METRIC --n $N --run "$RUN" > "$RUN/$role.log" 2>&1
    echo "== $DATA $N $role exit $?"; grep -E "timed median|Error" "$RUN/$role.log" | tail -2
  done
  $PY "$HERE/compare_native.py" "$RUN"
done

#!/bin/bash
# Kernel ladder (Fig. "ladder"): FAISS and the three AnchorK stages, 512 queries at offset 4096, K = 10, one GPU.
# One fresh process per role; FAISS first (it writes the reference every other role is checked against).
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
PY=${PY:-python}
RES=${ANCHORK_RESULTS:-$HERE/../../results}
SCR=${ANCHORK_SCRATCH:-$HERE/../../scratch}
for spec in "deep ip 10000000" "laion ip 20000000" "datacomp ip 12800000" "bigann l2 10000000"; do
  set -- $spec; DATA=$1; METRIC=$2; N=$3
  RUN=$RES/one_gpu/runs/${DATA}_${METRIC}_n${N}_q512_off4096; mkdir -p "$RUN"
  for role in faiss anchork_s1 anchork_s2 anchork; do
    $PY -u "$HERE/role.py" --role $role --data $DATA --metric $METRIC --n $N --nq 512 --qoff 4096 --ks 10 \
      --run "$RUN" --refdir "$SCR/one_gpu/${DATA}_${METRIC}_n${N}" > "$RUN/$role.log" 2>&1
    echo "== $DATA $role exit $?"; grep -E "ms ok|Error" "$RUN/$role.log" | tail -1
  done
done
$PY "$HERE/summarize.py"

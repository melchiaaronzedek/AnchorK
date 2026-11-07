#!/bin/bash
# Start-up / break-even grid. For every (nq, K) and both orders (fwd: FAISS first, rev: AnchorK first; the rev
# order runs with a warm kernel cache, as the break-even numbers use), two fresh processes, then compare_cold.py.
#   DATA=deep METRIC=ip N=10000000 QS="512" KS="10" bash cold_grid.sh
#   DATA=datacomp METRIC=ip N=12800000 ...      DATA=bigann METRIC=l2 N=10000000 ...
HERE=$(cd "$(dirname "$0")" && pwd)
PY=${PY:-python}
RES=${ANCHORK_RESULTS:-$HERE/../../results}
for nq in ${QS:-512}; do for k in ${KS:-10}; do for order in fwd rev; do
  RUN=$RES/startup/${DATA}_q${nq}_k${k}_${order}; mkdir -p "$RUN"
  roles="faiss anchork"; [ $order = rev ] && roles="anchork faiss"
  for role in $roles; do
    timeout 30m $PY -u "$HERE/cold.py" --role $role --data $DATA --metric $METRIC --n $N --nq $nq --qoff 5632 --k $k \
      --run "$RUN" > "$RUN/$role.log" 2>&1
    echo "== $DATA q$nq k$k $order $role exit $?"; grep -E "setup|Error" "$RUN/$role.log" | tail -2
  done
  $PY "$HERE/compare_cold.py" "$RUN"
done; done; done

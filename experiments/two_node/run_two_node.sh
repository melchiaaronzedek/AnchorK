#!/bin/bash
# Two nodes x 4 GPUs, Deep1B and BIGANN 1B (two-node table). Runs the roles one after another in one allocation.
#   LAUNCH="<command that starts 8 processes, 4 per node, with RANK / WORLD_SIZE / LOCAL_RANK set>" \
#   DS=deep N=1000000000 bash run_two_node.sh
# Example LAUNCH values:
#   torchrun:  LAUNCH="torchrun --nnodes 2 --nproc-per-node 4 --rdzv-backend c10d --rdzv-endpoint HOST:29500 --no-python"
#   a batch scheduler: a wrapper script that exports RANK, WORLD_SIZE and LOCAL_RANK from its task variables and
#   then executes its arguments, started with 4 tasks per node.
# Env: ROLES (default "ref anchork faissb anchorkb"), KS (default 10,100,1000), WARM (default 8), FLAGS,
#      ANCHORK_IFACE (network interface whose address rank 0 publishes), PY.
HERE=$(cd "$(dirname "$0")" && pwd)
PY=${PY:-python}
RES=${ANCHORK_RESULTS:-$HERE/../../results}; SCR=${ANCHORK_SCRATCH:-$HERE/../../scratch}
DS=${DS:-deep}; N=${N:-1000000000}; KS=${KS:-10,100,1000}; WARM=${WARM:-8}; TAG=${TAG:-${DS}_2x4}
RUN=$SCR/two_node/$TAG; mkdir -p "$RUN" "$RES/two_node"
export NCCL_DEBUG=${NCCL_DEBUG:-WARN} PYTHONUNBUFFERED=1
for role in ${ROLES:-ref anchork faissb anchorkb}; do
  extra=""
  case $role in
    ref|reft) extra="--refdir $RUN/R --save_ref 1";;
    anchork) extra="--refdir $RUN/R";;
    faissb|anchorkb) extra="--refdir $RUN/R --bdir $RUN/bytes";;
  esac
  rm -rf "$RUN/rdv_$role"
  t0=$(date +%s)
  $LAUNCH $PY -u "$HERE/dist.py" --role $role --warm $WARM --reps 7 --ds $DS --n $N --ks $KS \
    --rdv "$RUN/rdv_$role" --name ${TAG}_$role $extra ${FLAGS:+--flags $FLAGS} > "$RES/two_node/${TAG}_$role.log" 2>&1
  echo "== $role exit $? after $(( $(date +%s) - t0 )) s"
  grep -E "CELL|Error|Traceback" "$RES/two_node/${TAG}_$role.log" | head -20
done

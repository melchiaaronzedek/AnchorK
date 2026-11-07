#!/bin/bash
# Multi-node / multi-GPU table: Deep1B and BIGANN 1B (2 x 4, also 1 x 8 and 3 x 4 for Deep1B) and DataComp 12.8M (1 x 8).
# Runs the roles one after another in one allocation, with the settings of the paper's numbers.
#   LAUNCH="<command that starts one process per GPU with RANK / WORLD_SIZE / LOCAL_RANK set>" \
#   DS=deep N=1000000000 LAYOUT=2x4 bash run_two_node.sh
# Example LAUNCH values:
#   torchrun:  LAUNCH="torchrun --nnodes 2 --nproc-per-node 4 --rdzv-backend c10d --rdzv-endpoint HOST:29500 --no-python"
#   a batch scheduler: a wrapper script that exports RANK, WORLD_SIZE and LOCAL_RANK from its task variables and
#   then executes its arguments, started with 4 tasks per node.
# Env: DS (deep, bigann, datacomp), N, LAYOUT (default 2x4, only names the runs and selects the rotation below),
#      ROLES (default "ref anchork faissb anchorkb"; also reft, anchorkb_u, anchorkc), SPLIT (--tile_split of anchorkb_u), KS (default 10,100,1000), WARM (default 8), REPS (default 7), FLAGS,
#      ROTATE (BF_ROTATE_GPUS of dist.py; default as below; needs CUDA_VISIBLE_DEVICES set),
#      ANCHORK_IFACE (network interface whose address rank 0 publishes), PY.
#
# faissb and anchorkb run K <= 100 and K = 1000 as two fresh sets of processes, with these settings:
#   dataset   K      faissb          anchorkb                                     BF_ROTATE_GPUS
#   deep      <=100  -               -                                            0
#   deep      1000   --qchunk 2048   -                                            1 on LAYOUT=1x8, otherwise 0
#   bigann    <=100  -               --l2_emu 1 --tie_skip 0.9                    1
#   bigann    1000   --qchunk 2048   --l2_emu 2 --tie_skip 0.9 --tie_chunk 1024   1
#   datacomp  <=100  -               -                                            0
#   datacomp  1000   -               --tie_skip 0.9                               0
# Results: <TAG>_<role>.json, and <TAG>_<role>_k1000.json for the K = 1000 run of faissb and anchorkb.
# anchorkb_u (anchorkb with --tile_split $SPLIT, no other flags, bytes compared with this TAG's faissb through --oldb;
# rotation 1 on deep and bigann) and anchorkc (canonical order, no flags; rotation as the K <= 100 row of the table) run
# all of KS in one set of processes.
HERE=$(cd "$(dirname "$0")" && pwd)
PY=${PY:-python}
RES=${ANCHORK_RESULTS:-$HERE/../../results}; SCR=${ANCHORK_SCRATCH:-$HERE/../../scratch}
DS=${DS:-deep}; N=${N:-1000000000}; KS=${KS:-10,100,1000}; WARM=${WARM:-8}; REPS=${REPS:-7}; LAYOUT=${LAYOUT:-2x4}
TAG=${TAG:-${DS}_$LAYOUT}
RUN=$SCR/two_node/$TAG; mkdir -p "$RUN" "$RES/two_node"
export NCCL_DEBUG=${NCCL_DEBUG:-WARN} PYTHONUNBUFFERED=1

settings() {   # role, K group (low | k1000): the flags of the table above
  case $DS:$1:$2 in
    deep:faissb:k1000|bigann:faissb:k1000) echo "--qchunk 2048";;
    bigann:anchorkb:low) echo "--l2_emu 1 --tie_skip 0.9";;
    bigann:anchorkb:k1000) echo "--l2_emu 2 --tie_skip 0.9 --tie_chunk 1024";;
    datacomp:anchorkb:k1000) echo "--tie_skip 0.9";;
  esac
}
rotate() {     # K group: BF_ROTATE_GPUS of the table above
  if [ -n "$ROTATE" ]; then echo "$ROTATE"; return; fi
  case $DS:$LAYOUT:$1 in
    bigann:*|deep:1x8:k1000) echo 1;;
    *) echo 0;;
  esac
}
run() {        # role, name, K list, K group
  local role=$1 name=$2 ks=$3 group=$4 extra="" t0 rot
  rot=$(rotate "$group")
  case $role in
    ref|reft) extra="--refdir $RUN/R --save_ref 1";;
    anchork) extra="--refdir $RUN/R";;
    faissb|anchorkb) extra="--refdir $RUN/R --bdir $RUN/bytes $(settings "$role" "$group")";;
    anchorkc) extra="--refdir $RUN/R --bdir $RUN/bytes";;
    anchorkb_u)
      role=anchorkb; extra="--refdir $RUN/R --bdir $RUN/bytes_u --oldb $RUN/bytes --tile_split $SPLIT"
      [ -n "$ROTATE" ] || case $DS in deep|bigann) rot=1;; *) rot=0;; esac;;
  esac
  rm -rf "$RUN/rdv_$name"
  t0=$(date +%s)
  BF_ROTATE_GPUS=$rot $LAUNCH $PY -u "$HERE/dist.py" --role $role --warm $WARM --reps $REPS --ds $DS --n $N \
    --ks $ks --rdv "$RUN/rdv_$name" --name $name $extra ${FLAGS:+--flags $FLAGS} > "$RES/two_node/$name.log" 2>&1
  echo "== $name exit $? after $(( $(date +%s) - t0 )) s"
  grep -E "CELL|Error|Traceback" "$RES/two_node/$name.log" | head -20
}
LOW=$(echo "$KS" | tr ',' '\n' | grep -vx 1000 | paste -sd,)
HIGH=$(echo "$KS" | tr ',' '\n' | grep -x 1000)
for role in ${ROLES:-ref anchork faissb anchorkb}; do
  case $role in
    faissb|anchorkb)
      [ -n "$LOW" ] && run $role ${TAG}_$role "$LOW" low
      [ -n "$HIGH" ] && run $role ${TAG}_${role}_k1000 1000 k1000
      ;;
    *) run $role ${TAG}_$role "$KS" low;;
  esac
done

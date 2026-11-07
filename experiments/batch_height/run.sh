#!/bin/bash
# Premise (H3) on one GPU, about 10 minutes. Results in results/batch_height/.
cd "$(dirname "$0")"
R=${ANCHORK_RESULTS:-../../results}/batch_height
for c in "deep ip 10000000" "datacomp ip 12800000" "bigann l2 10000000"; do set -- $c
  python batch_height.py --data $1 --metric $2 --n $3 --out $R/$1.json
done

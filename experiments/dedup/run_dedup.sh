#!/bin/bash
# DataComp 12.8M near-duplicate job on one GPU: AnchorK, then FAISS; byte comparison of the two outputs (hashes) and
# keep / drop at t = 0.9. Results in $ANCHORK_RESULTS/dedup/single/.
HERE=$(cd "$(dirname "$0")" && pwd)
PY=${PY:-python}
RES=${ANCHORK_RESULTS:-$HERE/../../results}; SCR=${ANCHORK_SCRATCH:-$HERE/../../scratch}
N=${N:-12800000}
OUT=$RES/dedup/single; mkdir -p "$OUT"
for m in anchork faiss; do
  timeout 150m $PY -u "$HERE/dedup.py" --method $m --n $N --out "$OUT" > "$OUT/$m.log" 2>&1
  echo "== $m exit $?"; tail -1 "$OUT/$m.log"
done
$PY - "$OUT" <<'P'
import json, sys
o = sys.argv[1]; a = json.load(open(f"{o}/faiss.json")); b = json.load(open(f"{o}/anchork.json"))
same = a.get("sha256_D") == b.get("sha256_D") and a.get("sha256_I") == b.get("sha256_I")
print("identical", same, "faiss total", a.get("total_s"), "anchork total", b.get("total_s"))
json.dump({"identical": same, "faiss_total_s": a.get("total_s"), "anchork_total_s": b.get("total_s")},
          open(f"{o}/compare.json", "w"), indent=1)
P
for m in anchork faiss; do
  $PY "$HERE/keepdrop.py" 0.9 "$SCR/dedup/datacomp_${N}_0_$m" > "$OUT/keepdrop_$m.json"; cat "$OUT/keepdrop_$m.json"
done

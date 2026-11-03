#!/bin/bash
# Build libtieemu_l2.so from tieemu_l2.cu and the verbatim FAISS 1.8.0 selection headers in faiss_v1.8.0/.
# The eight k buckets are separate translation units (compiled in parallel, bounded compiler memory).
# Env: CUDA_HOME (default /usr/local/cuda), CUDA_ARCH (default 90), OBJDIR, OUTLIB, EXTRA (extra nvcc flags).
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
CUDA=${CUDA_HOME:-/usr/local/cuda}
ARCH=${CUDA_ARCH:-90}
OBJ=${OBJDIR:-$HERE/build_l2}; mkdir -p "$OBJ"
OUT=${OUTLIB:-$HERE/libtieemu_l2.so}
FLAGS="-O3 -std=c++17 -Xcompiler -fPIC -gencode arch=compute_${ARCH},code=sm_${ARCH} -I$HERE/faiss_v1.8.0 -I$CUDA/include -diag-suppress 177 $EXTRA"
pids=()
for b in 0 1 2 3 4 5 6 7; do
  "$CUDA/bin/nvcc" $FLAGS -DTIE_BUCKET=$b -c -o "$OBJ/b$b.o" "$HERE/tieemu_l2.cu" > "$OBJ/b$b.log" 2>&1 & pids+=($!)
done
"$CUDA/bin/nvcc" $FLAGS -c -o "$OBJ/disp.o" "$HERE/tieemu_l2.cu" > "$OBJ/disp.log" 2>&1
rc=0; for p in "${pids[@]}"; do wait $p || rc=1; done
if [ $rc != 0 ]; then grep -l -i "error\|Killed\|Segmentation" "$OBJ"/*.log; grep -h -i -A3 " error" "$OBJ"/*.log | head -40; exit 1; fi
"$CUDA/bin/nvcc" -shared -o "$OUT" "$OBJ"/b*.o "$OBJ/disp.o" -L"$CUDA/lib64" -L"$CUDA/lib" -lcudart
echo "built $OUT"

#!/bin/bash
# Build libtdtr.so (exact FMA-chain re-scoring used by TDTR). No fast-math: FTZ would change the chain's bits.
# Env: CUDA_HOME (default /usr/local/cuda), CUDA_ARCH (default 90 = H100/H200).
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
CUDA=${CUDA_HOME:-/usr/local/cuda}
ARCH=${CUDA_ARCH:-90}
"$CUDA/bin/nvcc" -O3 -std=c++17 -Xcompiler -fPIC -gencode arch=compute_${ARCH},code=sm_${ARCH} -I"$CUDA/include" \
  -shared -o "$HERE/libtdtr.so" "$HERE/tdtr_chain.cu" -L"$CUDA/lib64" -L"$CUDA/lib" -lcudart
echo "built $HERE/libtdtr.so"

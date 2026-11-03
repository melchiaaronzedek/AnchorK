#!/bin/bash
# Build the three CUDA libraries of the package (needs nvcc 12.x; CUDA_HOME, CUDA_ARCH as in the scripts below).
set -e
ROOT=$(cd "$(dirname "$0")" && pwd)
bash "$ROOT/anchork/build_tdtr.sh"
bash "$ROOT/anchork/tieemu/build.sh"
bash "$ROOT/anchork/tieemu/build_l2.sh"

#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
mkdir -p build
nvcc -std=c++17 -O3 -gencode arch=compute_86,code=sm_86 -gencode arch=compute_86,code=compute_86 \
    --fmad=false --prec-div=true --prec-sqrt=true --ftz=false -Xcompiler=-fPIC \
    --shared kernels.cu -o build/libsoea_cuda.tmp.so
mv -f build/libsoea_cuda.tmp.so build/libsoea_cuda.so
python3 build_bbob.py

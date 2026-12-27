#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -z "${CUDA_HOME:-}" ]]; then
    nvcc="$(command -v nvcc || true)"
    CUDA_HOME="${nvcc:+$(dirname "$(dirname "$(readlink -f "$nvcc")")")}"
    CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
fi
BUILD_DIR="${SGMEM_BUILD_DIR:-$HERE/../build}"
mkdir -p "$BUILD_DIR"
tmp="$(mktemp "$BUILD_DIR/.collector.XXXXXXXX")"
trap 'rm -f "$tmp"' EXIT
"${CXX:-g++}" -std=c++17 -O2 -g -fPIC -shared -fno-omit-frame-pointer \
  -Wall -Wextra -Wno-unused-parameter -Wno-unused-variable \
  -I"$CUDA_HOME/include" -I"$CUDA_HOME/include/cccl" -I"$CUDA_HOME/extras/CUPTI/include" \
  "$HERE/sgmem_cupti.cpp" -L"$CUDA_HOME/lib64" -L"$CUDA_HOME/extras/CUPTI/lib64" \
  -Wl,--no-as-needed -lcupti -ldl -lpthread \
  -Wl,-rpath,"$CUDA_HOME/lib64:$CUDA_HOME/extras/CUPTI/lib64" -o "$tmp"
chmod 755 "$tmp"
mv "$tmp" "$BUILD_DIR/libsgmem_cupti.so"

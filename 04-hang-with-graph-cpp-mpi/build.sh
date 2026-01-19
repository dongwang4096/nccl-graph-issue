#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

OUT="${OUT:-repro}"


CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
NCCL_HOME="${NCCL_HOME:-}"

MPI_CXX="${MPI_CXX:-mpicxx}"
NVCC="${NVCC:-${CUDA_HOME}/bin/nvcc}"

NCCL_INC=()
NCCL_LIB=()
if [[ -n "${NCCL_HOME}" ]]; then
  NCCL_INC=(-I"${NCCL_HOME}/include")
  NCCL_LIB=(-L"${NCCL_HOME}/lib" -L"${NCCL_HOME}/lib64")
fi

MPI_CFLAGS=()
MPI_LDFLAGS=()
if "${MPI_CXX}" --showme:compile >/dev/null 2>&1; then
  MPI_CFLAGS=($("${MPI_CXX}" --showme:compile))
  MPI_LDFLAGS=($("${MPI_CXX}" --showme:link))
fi

"${NVCC}" -O2 -std=c++17 -lineinfo -c repro.cu -o repro.o \
  -ccbin "${MPI_CXX}" \
  "${NCCL_INC[@]}" \
  "${MPI_CFLAGS[@]}"

"${MPI_CXX}" repro.o -o "${OUT}" \
  -L"${CUDA_HOME}/lib64" -lcudart \
  "${NCCL_LIB[@]}" -lnccl \
  "${MPI_LDFLAGS[@]}" \
  -ldl -lpthread

echo "built: $(pwd)/${OUT}"


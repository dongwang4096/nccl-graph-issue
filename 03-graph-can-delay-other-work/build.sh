#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

nvcc -O2 -std=c++17 -lineinfo graph_delays_other_work.cu -o graph_delays_other_work
echo "built: $(pwd)/graph_delays_other_work"


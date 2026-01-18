#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

MC="${CUDA_DEVICE_MAX_CONNECTIONS:-4}"

echo "=== no-graph (B submitted via many API calls) ==="
CUDA_DEVICE_MAX_CONNECTIONS="$MC" ./graph_delays_other_work --b-graph 0 \
  --b-streams 16 --b-ops 2000 --b-bytes $((256*1024*1024)) --b-replays 4 \
  --a-start-ms 5 --a-bytes $((4*1024*1024))

echo
echo "=== graph (B captured+replayed, bursty submission) ==="
CUDA_DEVICE_MAX_CONNECTIONS="$MC" ./graph_delays_other_work --b-graph 1 \
  --b-streams 16 --b-ops 2000 --b-bytes $((256*1024*1024)) --b-replays 4 \
  --a-start-ms 5 --a-bytes $((4*1024*1024))


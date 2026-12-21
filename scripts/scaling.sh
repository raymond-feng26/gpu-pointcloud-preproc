#!/usr/bin/env bash
# Scaling study: latency of each backend as the number of points per frame grows.
# Writes one CSV per (backend, size) into results/, ready for plotting.
#
#   scripts/scaling.sh            # cpu + pcl + gpu
#   BACKENDS="cpu pcl" scripts/scaling.sh
set -euo pipefail
cd "$(dirname "$0")/.."

BACKENDS=${BACKENDS:-"cpu pcl gpu"}
BUILD=${BUILD:-build}
mkdir -p results

# Denser sensors: (beams, azimuth) -> roughly 30k, 120k, 250k, 500k points per frame.
for cfg in "32 1024" "64 2048" "128 2048" "128 4096"; do
  set -- $cfg
  dir="data/synthetic_${1}x${2}"
  [ -d "$dir" ] || "$BUILD/gen_synthetic" --out "$dir" --frames 10 --beams "$1" --azimuth "$2" > /dev/null
  for b in $BACKENDS; do
    echo "== $b on ${1}x${2}"
    "$BUILD/pcp_bench" --data "$dir" --backend "$b" --iters 50 \
      --csv "results/${b}_${1}x${2}.csv" | tail -1
  done
done

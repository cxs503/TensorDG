#!/usr/bin/env bash
# Run the Double Mach Reflection benchmark.
# Usage: bash benchmarks/DG-EULER-2D-DOUBLE-MACH/run.sh
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHONPATH=. python3 scripts/run_dmr_triple_point.py \
  --nx 256 --ny 64 --degree 1 --time 0.2 --cfl 0.2 --limiter tvb \
  --out benchmarks/DG-EULER-2D-DOUBLE-MACH/results

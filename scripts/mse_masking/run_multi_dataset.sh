#!/usr/bin/env bash
# Run MSE masking on ETTh2/ETTm1/ETTm2 (1 seed each).
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

export GPU="${GPU:-2}"
export POOL_FACTOR="${POOL_FACTOR:-16}"

for DS in etth2 ettm1 ettm2; do
    echo "================================ ${DS} MSE pool=${POOL_FACTOR} ================================"
    DATASET="${DS}" bash "${PROJECT_ROOT}/scripts/mse_masking/run_pilot.sh"
done

echo "[done] multi-dataset complete"

#!/usr/bin/env bash
# ETTh1 MSE sweep with pool_factor=16 (stochastic top-k), seeds 1-3.
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

export GPU="${GPU:-2}"
export POOL_FACTOR="${POOL_FACTOR:-16}"

for S in 1 2 3; do
    echo "================================ MSE pool=${POOL_FACTOR} seed=${S} ================================"
    SEED="${S}" DATASET=etth1 bash "${PROJECT_ROOT}/scripts/mse_masking/run_pilot.sh"
done

echo "[done] stochastic sweep complete"

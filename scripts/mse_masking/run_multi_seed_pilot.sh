#!/usr/bin/env bash
# ETTh1 multi-seed sweep: random + MSE for seeds 2 and 3.
# Combined with seed 1 (already in baseline_reproduction.csv / pilot.csv) gives 3 seeds per arm.
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

export GPU="${GPU:-2}"

for S in 2 3; do
    echo "================================ random seed=${S} ================================"
    SEED="${S}" bash "${PROJECT_ROOT}/scripts/mse_masking/run_baseline.sh" etth1
done

for S in 2 3; do
    echo "================================ MSE seed=${S} ================================"
    SEED="${S}" DATASET=etth1 bash "${PROJECT_ROOT}/scripts/mse_masking/run_pilot.sh"
done

echo "[done] multi-seed sweep complete"

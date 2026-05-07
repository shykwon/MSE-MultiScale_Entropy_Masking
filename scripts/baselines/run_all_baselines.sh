#!/usr/bin/env bash
# Run SimMTM and ST-MTM baselines sequentially.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "========== SimMTM =========="
bash "${SCRIPT_DIR}/run_simmtm.sh"

echo "========== ST-MTM =========="
bash "${SCRIPT_DIR}/run_stmtm.sh"

echo "[done] all baselines complete"

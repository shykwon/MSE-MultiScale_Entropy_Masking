#!/usr/bin/env bash
# Random-masking PatchTST baseline: pretrain once per ETT dataset, then
# finetune on every horizon. Test scores append to results/baseline_reproduction.csv.
#
# Usage:
#   bash scripts/mse_masking/run_baseline.sh                # all 4 datasets
#   bash scripts/mse_masking/run_baseline.sh etth1          # one dataset
#
# Env vars:
#   GPU              CUDA device (default: 2)
#   PRETRAIN_EPOCHS  default 100
#   FINETUNE_EPOCHS  default 20
#   MODEL_ID         tag for separate sweeps (default: 1)
#   SEED             when set, overrides MODEL_ID and exports PATCHTST_SEED
#   CTX              context length (default: 512)
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SSL_DIR="${PROJECT_ROOT}/PatchTST/PatchTST_self_supervised"
RESULTS_CSV="${PROJECT_ROOT}/results/baseline_reproduction.csv"
LOG_DIR="${PROJECT_ROOT}/results/logs"
mkdir -p "$(dirname "${RESULTS_CSV}")" "${LOG_DIR}"

GPU="${GPU:-2}"
PRETRAIN_EPOCHS="${PRETRAIN_EPOCHS:-100}"
FINETUNE_EPOCHS="${FINETUNE_EPOCHS:-20}"
if [[ -n "${SEED:-}" ]]; then
    MODEL_ID="${SEED}"
    export PATCHTST_SEED="${SEED}"
fi
MODEL_ID="${MODEL_ID:-1}"
CTX="${CTX:-512}"
PATCH_LEN=12
STRIDE=12
MASK_RATIO=0.4

if [[ $# -gt 0 ]]; then
    DATASETS=("$@")
else
    DATASETS=(etth1 etth2 ettm1 ettm2)
fi
HORIZONS=(96 192 336 720)

if [[ ! -s "${RESULTS_CSV}" ]]; then
    echo "timestamp,dataset,horizon,context,patch_len,stride,mask_ratio,pretrain_epochs,finetune_epochs,model_id,test_mse,test_mae,pretrain_log,finetune_log" > "${RESULTS_CSV}"
fi

export CUDA_VISIBLE_DEVICES="${GPU}"
export PATCHTST_DEVICE=0

cd "${SSL_DIR}"

for DSET in "${DATASETS[@]}"; do
    PRETRAIN_TAG="patchtst_pretrained_cw${CTX}_patch${PATCH_LEN}_stride${STRIDE}_epochs-pretrain${PRETRAIN_EPOCHS}_mask${MASK_RATIO}_model${MODEL_ID}"
    PRETRAIN_CKPT="saved_models/${DSET}/masked_patchtst/based_model/${PRETRAIN_TAG}.pth"
    PRETRAIN_LOG="${LOG_DIR}/${DSET}_seed${MODEL_ID}_pretrain.log"

    if [[ -f "${PRETRAIN_CKPT}" ]]; then
        echo "[skip pretrain] ${DSET} -> ${PRETRAIN_CKPT} exists"
    else
        echo "[pretrain] ${DSET} | epochs=${PRETRAIN_EPOCHS} | log=${PRETRAIN_LOG}"
        python patchtst_pretrain.py \
            --dset_pretrain "${DSET}" \
            --context_points "${CTX}" \
            --patch_len "${PATCH_LEN}" --stride "${STRIDE}" \
            --mask_ratio "${MASK_RATIO}" \
            --n_epochs_pretrain "${PRETRAIN_EPOCHS}" \
            --pretrained_model_id "${MODEL_ID}" \
            > "${PRETRAIN_LOG}" 2>&1
    fi

    for H in "${HORIZONS[@]}"; do
        FINETUNE_LOG="${LOG_DIR}/${DSET}_seed${MODEL_ID}_h${H}_finetune.log"
        echo "[finetune] ${DSET} h=${H} | log=${FINETUNE_LOG}"
        python patchtst_finetune.py \
            --is_finetune 1 \
            --dset_finetune "${DSET}" \
            --context_points "${CTX}" \
            --target_points "${H}" \
            --patch_len "${PATCH_LEN}" --stride "${STRIDE}" \
            --n_epochs_finetune "${FINETUNE_EPOCHS}" \
            --pretrained_model "${PRETRAIN_CKPT}" \
            --finetuned_model_id "${MODEL_ID}" \
            > "${FINETUNE_LOG}" 2>&1

        ACC_CSV="saved_models/${DSET}/masked_patchtst/based_model/${DSET}_patchtst_finetuned_cw${CTX}_tw${H}_patch${PATCH_LEN}_stride${STRIDE}_epochs-finetune${FINETUNE_EPOCHS}_model${MODEL_ID}_acc.csv"
        if [[ -f "${ACC_CSV}" ]]; then
            MSE=$(python -c "import pandas as pd; print(pd.read_csv('${ACC_CSV}').iloc[0]['mse'])")
            MAE=$(python -c "import pandas as pd; print(pd.read_csv('${ACC_CSV}').iloc[0]['mae'])")
            TS=$(date -Iseconds)
            echo "${TS},${DSET},${H},${CTX},${PATCH_LEN},${STRIDE},${MASK_RATIO},${PRETRAIN_EPOCHS},${FINETUNE_EPOCHS},${MODEL_ID},${MSE},${MAE},${PRETRAIN_LOG},${FINETUNE_LOG}" >> "${RESULTS_CSV}"
            echo "  -> mse=${MSE} mae=${MAE}"
        else
            echo "  !! missing ${ACC_CSV}"
        fi
    done
done

echo "[done] results -> ${RESULTS_CSV}"

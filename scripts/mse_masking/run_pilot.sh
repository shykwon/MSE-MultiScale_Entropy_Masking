#!/usr/bin/env bash
# MSE-guided masking: pretrain + finetune on all 4 horizons of one dataset.
# Test scores append to results/pilot.csv.
#
# Usage:
#   bash scripts/mse_masking/run_pilot.sh
#   DATASET=etth2 POOL_FACTOR=16 SEED=2 bash scripts/mse_masking/run_pilot.sh
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SSL_DIR="${PROJECT_ROOT}/PatchTST/PatchTST_self_supervised"
PILOT_CSV="${PROJECT_ROOT}/results/pilot.csv"
LOG_DIR="${PROJECT_ROOT}/results/logs"
mkdir -p "$(dirname "${PILOT_CSV}")" "${LOG_DIR}"

GPU="${GPU:-2}"
DATASET="${DATASET:-etth1}"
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
POOL_FACTOR="${POOL_FACTOR:-4}"
if [[ "${POOL_FACTOR}" == "4" ]]; then
    MASK_TAG="msemask"
else
    MASK_TAG="msemask_p${POOL_FACTOR}"
fi

if [[ ! -s "${PILOT_CSV}" ]]; then
    echo "timestamp,dataset,horizon,context,patch_len,stride,mask_ratio,mask_type,pretrain_epochs,finetune_epochs,model_id,test_mse,test_mae,pretrain_log,finetune_log" > "${PILOT_CSV}"
fi

export CUDA_VISIBLE_DEVICES="${GPU}"
export PATCHTST_DEVICE=0

PRETRAIN_TAG="patchtst_pretrained_${MASK_TAG}_cw${CTX}_patch${PATCH_LEN}_stride${STRIDE}_epochs-pretrain${PRETRAIN_EPOCHS}_mask${MASK_RATIO}_model${MODEL_ID}"
PRETRAIN_CKPT="${SSL_DIR}/saved_models/${DATASET}/masked_patchtst/based_model/${PRETRAIN_TAG}.pth"
PRETRAIN_LOG="${LOG_DIR}/${DATASET}_${MASK_TAG}_seed${MODEL_ID}_pretrain.log"

if [[ -f "${PRETRAIN_CKPT}" ]]; then
    echo "[skip pretrain] ${DATASET} ${MASK_TAG} -> ${PRETRAIN_CKPT} exists"
else
    echo "[pretrain ${MASK_TAG}] ${DATASET} | epochs=${PRETRAIN_EPOCHS} | log=${PRETRAIN_LOG}"
    cd "${PROJECT_ROOT}"
    python mse_masking/patchtst_pretrain_mse.py \
        --dset_pretrain "${DATASET}" \
        --context_points "${CTX}" \
        --patch_len "${PATCH_LEN}" --stride "${STRIDE}" \
        --mask_ratio "${MASK_RATIO}" \
        --n_epochs_pretrain "${PRETRAIN_EPOCHS}" \
        --pretrained_model_id "${MODEL_ID}" \
        --mse_pool_factor "${POOL_FACTOR}" \
        > "${PRETRAIN_LOG}" 2>&1
fi

cd "${SSL_DIR}"
# Finetune model_id namespace: separate from random baseline so saved files
# don't collide. 9x = pool=4, 8x = pool=16, 7x = anything else.
case "${POOL_FACTOR}" in
    4)  FT_PREFIX="9" ;;
    16) FT_PREFIX="8" ;;
    *)  FT_PREFIX="7" ;;
esac
for H in 96 192 336 720; do
    FINETUNE_LOG="${LOG_DIR}/${DATASET}_${MASK_TAG}_seed${MODEL_ID}_h${H}_finetune.log"
    echo "[finetune] ${DATASET} ${MASK_TAG} h=${H} | log=${FINETUNE_LOG}"
    python patchtst_finetune.py \
        --is_finetune 1 \
        --dset_finetune "${DATASET}" \
        --context_points "${CTX}" \
        --target_points "${H}" \
        --patch_len "${PATCH_LEN}" --stride "${STRIDE}" \
        --n_epochs_finetune "${FINETUNE_EPOCHS}" \
        --pretrained_model "${PRETRAIN_CKPT}" \
        --finetuned_model_id "${FT_PREFIX}${MODEL_ID}" \
        > "${FINETUNE_LOG}" 2>&1

    ACC_CSV="saved_models/${DATASET}/masked_patchtst/based_model/${DATASET}_patchtst_finetuned_cw${CTX}_tw${H}_patch${PATCH_LEN}_stride${STRIDE}_epochs-finetune${FINETUNE_EPOCHS}_model${FT_PREFIX}${MODEL_ID}_acc.csv"
    if [[ -f "${ACC_CSV}" ]]; then
        MSE=$(python -c "import pandas as pd; print(pd.read_csv('${ACC_CSV}').iloc[0]['mse'])")
        MAE=$(python -c "import pandas as pd; print(pd.read_csv('${ACC_CSV}').iloc[0]['mae'])")
        TS=$(date -Iseconds)
        echo "${TS},${DATASET},${H},${CTX},${PATCH_LEN},${STRIDE},${MASK_RATIO},${MASK_TAG},${PRETRAIN_EPOCHS},${FINETUNE_EPOCHS},${MODEL_ID},${MSE},${MAE},${PRETRAIN_LOG},${FINETUNE_LOG}" >> "${PILOT_CSV}"
        echo "  -> mse=${MSE} mae=${MAE}"
    else
        echo "  !! missing ${ACC_CSV}"
    fi
done

echo "[done] pilot results -> ${PILOT_CSV}"

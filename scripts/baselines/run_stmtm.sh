#!/usr/bin/env bash
# ST-MTM baseline: pretrain + finetune on all 4 ETT datasets.
set -euo pipefail

STMTM_DIR="/home/sheda7788/project/mse_ssl/st-mtm"
LOG_DIR="/home/sheda7788/project/mse_ssl/results/logs"
mkdir -p "${LOG_DIR}"

export CUDA_VISIBLE_DEVICES=2

cd "${STMTM_DIR}"

# Per-dataset hyperparameters: data_path, data_name, e_layers, n_heads, d_model, d_ff, kernel_size, batch_size
declare -A CFG
CFG[ETTh1]="ETTh1.csv ETTh1 1 8 16 64 200 4"
CFG[ETTh2]="ETTh2.csv ETTh2 1 4 16 64 50 4"
CFG[ETTm1]="ETTm1.csv ETTm1 1 16 32 32 100 4"
CFG[ETTm2]="ETTm2.csv ETTm2 2 4 16 128 200 4"

SEQ_LEN=512

for DS in ETTh1 ETTh2 ETTm1 ETTm2; do
    read -r DPATH DNAME ELAYERS NHEADS DMODEL DFF KERNEL BS <<< "${CFG[$DS]}"
    echo "================================ ST-MTM ${DS} pretrain ================================"
    python -u run.py \
        --task_name pretrain \
        --root_path datasets/ \
        --data_path "${DPATH}" \
        --model_id STMTM_L${SEQ_LEN} \
        --model STMTM \
        --data "${DNAME}" \
        --features M \
        --seq_len "${SEQ_LEN}" \
        --e_layers "${ELAYERS}" \
        --enc_in 7 --dec_in 7 --c_out 7 \
        --n_heads "${NHEADS}" \
        --d_model "${DMODEL}" \
        --d_ff "${DFF}" \
        --kernel_size "${KERNEL}" \
        --seg_len 25 \
        --p_tmask 0.2 \
        --topk 3 \
        --learning_rate 0.001 \
        --batch_size "${BS}" \
        --train_epochs 50 \
        > "${LOG_DIR}/stmtm_${DS}_pretrain.log" 2>&1

    for H in 96 192 336 720; do
        echo "  [finetune] ${DS} h=${H}"
        python -u run.py \
            --task_name finetune \
            --is_training 1 \
            --root_path datasets/ \
            --data_path "${DPATH}" \
            --model_id STMTM_L${SEQ_LEN} \
            --model STMTM \
            --data "${DNAME}" \
            --features M \
            --seq_len "${SEQ_LEN}" \
            --pred_len "${H}" \
            --e_layers "${ELAYERS}" \
            --enc_in 7 --dec_in 7 --c_out 7 \
            --n_heads "${NHEADS}" \
            --d_model "${DMODEL}" \
            --d_ff "${DFF}" \
            --kernel_size "${KERNEL}" \
            --seg_len 25 \
            --p_tmask 0.2 \
            --topk 3 \
            --learning_rate 0.0001 \
            --dropout 0.2 \
            --batch_size "${BS}" \
            > "${LOG_DIR}/stmtm_${DS}_h${H}_finetune.log" 2>&1
    done
    echo "[done] ST-MTM ${DS}"
done

echo "[done] ST-MTM all datasets complete"

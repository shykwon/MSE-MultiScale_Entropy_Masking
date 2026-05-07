#!/usr/bin/env bash
# SimMTM baseline: pretrain + finetune on all 4 ETT datasets.
# Uses seq_len=336 because full-sequence attention OOMs at 512 on a single GPU.
set -euo pipefail

SIMMTM_DIR="/home/sheda7788/project/mse_ssl/SimMTM/SimMTM_Forecasting"
LOG_DIR="/home/sheda7788/project/mse_ssl/results/logs"
mkdir -p "${LOG_DIR}"

export CUDA_VISIBLE_DEVICES=2

cd "${SIMMTM_DIR}"

# Per-dataset hyperparameters: data_path, data_name, e_layers, n_heads, d_model, d_ff, positive_nums, ft_dropout, ft_batch
declare -A CFG
CFG[ETTh1]="ETTh1.csv ETTh1 3 16 32 64 3 0.2 4"
CFG[ETTh2]="ETTh2.csv ETTh2 2 8 8 32 3 0.4 4"
CFG[ETTm1]="ETTm1.csv ETTm1 2 8 32 64 3 0 4"
CFG[ETTm2]="ETTm2.csv ETTm2 3 8 8 16 2 0 4"

SEQ_LEN=336

for DS in ETTh1 ETTh2 ETTm1 ETTm2; do
    read -r DPATH DNAME ELAYERS NHEADS DMODEL DFF POSNUMS FT_DROP FT_BS <<< "${CFG[$DS]}"
    echo "================================ SimMTM ${DS} pretrain ================================"
    python -u run.py \
        --task_name pretrain \
        --root_path ./dataset/ETT-small/ \
        --data_path "${DPATH}" \
        --model_id "${DNAME}_L${SEQ_LEN}" \
        --model SimMTM \
        --data "${DNAME}" \
        --features M \
        --seq_len "${SEQ_LEN}" \
        --e_layers "${ELAYERS}" \
        --enc_in 7 --dec_in 7 --c_out 7 \
        --n_heads "${NHEADS}" \
        --d_model "${DMODEL}" \
        --d_ff "${DFF}" \
        --positive_nums "${POSNUMS}" \
        --mask_rate 0.5 \
        --learning_rate 0.001 \
        --batch_size 4 \
        --train_epochs 50 \
        --use_gpu True --gpu 0 \
        > "${LOG_DIR}/simmtm_${DS}_pretrain.log" 2>&1

    for H in 96 192 336 720; do
        echo "  [finetune] ${DS} h=${H}"
        python -u run.py \
            --task_name finetune \
            --is_training 1 \
            --root_path ./dataset/ETT-small/ \
            --data_path "${DPATH}" \
            --model_id "${DNAME}_L${SEQ_LEN}" \
            --model SimMTM \
            --data "${DNAME}" \
            --features M \
            --seq_len "${SEQ_LEN}" \
            --label_len 48 \
            --pred_len "${H}" \
            --e_layers "${ELAYERS}" \
            --enc_in 7 --dec_in 7 --c_out 7 \
            --n_heads "${NHEADS}" \
            --d_model "${DMODEL}" \
            --d_ff "${DFF}" \
            --learning_rate 0.0001 \
            --dropout "${FT_DROP}" \
            --batch_size "${FT_BS}" \
            --use_gpu True --gpu 0 \
            > "${LOG_DIR}/simmtm_${DS}_h${H}_finetune.log" 2>&1
    done
    echo "[done] SimMTM ${DS}"
done

echo "[done] SimMTM all datasets complete"

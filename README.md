# MSE-Guided Masking for PatchTST Self-Supervised Forecasting

Multi-Scale Entropy (MSE) guided patch masking for PatchTST self-supervised
pretraining on ETT datasets. The masker biases the masking distribution toward
high-complexity regions of the input, derived from a pre-computed multi-scale
sample-entropy map.

## Repository layout

```
mse_ssl/
├── mse_masking/            MSE masking implementation
│   ├── complexity_utils.py     coarse-grain + local SampEn
│   ├── precompute_complexity.py  build per-dataset (C, S, T) cache
│   ├── mse_masker.py            MSEMasker (top-k / stochastic top-k)
│   ├── mse_callbacks.py         PatchTST training callback
│   ├── datautils_mse.py         dataloader with index-capturing sampler
│   ├── index_capture.py         IndexCapturingBatchSampler
│   ├── patchtst_pretrain_mse.py pretraining entrypoint
│   ├── viz_complexity.py        complexity-map visualisation
│   └── sanity_check.py          end-to-end integration test
│
├── PatchTST/PatchTST_self_supervised/  upstream PatchTST (minimal patches)
├── SimMTM/SimMTM_Forecasting/          baseline (clone)
├── st-mtm/                             baseline (clone)
│
├── cache/complexity/        precomputed entropy maps (.npy + meta.json)
├── results/                 CSV results, summary tables, figures
├── scripts/
│   ├── mse_masking/         pretrain + finetune drivers (random / MSE)
│   └── baselines/           SimMTM, ST-MTM drivers
└── requirements_freeze.txt
```

## Setup

```bash
conda create -n patchtst-mse python=3.10
conda activate patchtst-mse

# Install torch matching the host CUDA driver, e.g.
pip install torch==2.1.0 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements_freeze.txt
```

ETT CSVs (`ETTh1.csv`, `ETTh2.csv`, `ETTm1.csv`, `ETTm2.csv`) are expected at
`dataset/ETT-small/` (or override with `ETT_ROOT=/path/to/ETT-small/`).

## Quick start

```bash
# 1. Build the complexity cache (one-time per dataset)
python mse_masking/precompute_complexity.py --dataset ETTh1
python mse_masking/precompute_complexity.py --dataset ETTh2
python mse_masking/precompute_complexity.py --dataset ETTm1
python mse_masking/precompute_complexity.py --dataset ETTm2

# 2. Random-masking baseline
bash scripts/mse_masking/run_baseline.sh

# 3. MSE-guided masking
DATASET=etth1 POOL_FACTOR=16 bash scripts/mse_masking/run_pilot.sh

# 4. Other baselines
bash scripts/baselines/run_stmtm.sh
bash scripts/baselines/run_simmtm.sh
```

Results land in `results/baseline_reproduction.csv`, `results/pilot.csv`, and
log files under `results/logs/`.

## Configuration

| Parameter         | Value                              |
|-------------------|------------------------------------|
| Input length      | 512 (336 for SimMTM, full-attention OOMs at 512) |
| Patch length      | 12                                 |
| Stride            | 12                                 |
| Mask ratio        | 0.4                                |
| Pretrain epochs   | 100 (PatchTST) / 50 (SimMTM, ST-MTM) |
| Finetune epochs   | 20 (PatchTST) / 10 (ST-MTM)        |
| Horizons          | 96, 192, 336, 720                  |

Common environment variables:

| Variable          | Purpose                                     |
|-------------------|---------------------------------------------|
| `GPU`             | CUDA device for runner scripts (default 2)  |
| `PATCHTST_DEVICE` | explicit device id within visible GPUs      |
| `PATCHTST_SEED`   | deterministic seed for pretrain + finetune  |
| `ETT_ROOT`        | override ETT CSV root                       |
| `POOL_FACTOR`     | MSE stochastic top-k pool width (4 = deterministic) |
| `DATASET`         | one of `etth1`, `etth2`, `ettm1`, `ettm2`   |

## Method

The masker reads a precomputed complexity map of shape `(C, S, T)` — channels,
scales, time. For each window:

1. The mask budget (`mask_ratio * seq_len`) is split across scales.
2. Within each scale, the top-k highest-entropy positions are picked. With
   `pool_factor > 1`, k positions are sampled uniformly from the top
   `pool_factor * k` candidates so masks vary across epochs for the same window.
3. Each picked centre paints a fixed-length region (`8 * scale` by default).
4. The timestep mask is converted to PatchTST's patch granularity by majority
   vote within each patch.

During validation/test the callback transparently falls back to random masking
so `valid_loss` remains comparable across runs.

## Results

Test MSE (lower is better), `seq_len=512` for all PatchTST variants, `336` for
SimMTM. Complete tables in `results/baseline_comparison.md`.

| Dataset | H   | Random | MSE (ours) | ST-MTM |
|---------|-----|--------|------------|--------|
| ETTh1   | 96  | 0.3681 | 0.3695     | 0.3820 |
|         | 192 | 0.4061 | 0.4074     | 0.4330 |
|         | 336 | 0.4381 | **0.4303** | 0.5390 |
|         | 720 | 0.4705 | **0.4679** | 0.5620 |
| ETTh2   | 96  | **0.2809** | 0.2923 | 0.2860 |
|         | 192 | 0.3579 | **0.3574** | 0.3700 |
|         | 336 | 0.3892 | 0.3878     | **0.3820** |
|         | 720 | 0.4300 | **0.4246** | 0.4270 |
| ETTm1   | 96  | **0.2863** | 0.2883 | 0.2940 |
|         | 192 | **0.3268** | 0.3271 | 0.3340 |
|         | 336 | 0.3591 | **0.3564** | 0.3710 |
|         | 720 | 0.4118 | **0.4080** | 0.4240 |
| ETTm2   | 96  | 0.1631 | **0.1623** | 0.1670 |
|         | 192 | 0.2175 | **0.2164** | 0.2170 |
|         | 336 | 0.2681 | 0.2711     | **0.2680** |
|         | 720 | 0.3563 | **0.3549** | 0.3650 |

Wins per method: MSE 11, Random 4, ST-MTM 2.

## Upstream patches

Minimal modifications applied to the cloned upstream repos:

- `PatchTST/.../patchtst_pretrain.py`, `patchtst_finetune.py`: read
  `PATCHTST_SEED` env var to seed `random`, `numpy`, `torch`.
- `PatchTST/.../datautils.py`: read `ETT_ROOT` env var for the data root.
- `PatchTST/.../src/basics.py`: read `PATCHTST_DEVICE` env var to override
  device selection within visible GPUs.
- `SimMTM/.../layers/SelfAttention_Family.py`: wrap `reformer_pytorch` import
  in try/except (optional dep).
- `SimMTM/.../data_provider/data_loader.py`: wrap `sktime` import in try/except
  to handle the API change (`utils.load_data` → `datasets.load_from_tsfile`).
- `st-mtm/exp/exp_stmtm.py`: drop the leading slash in TensorBoard scalar tag
  (`"/pretrain_loss"` → `"pretrain_loss"`).

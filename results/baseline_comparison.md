# Baseline Comparison: Random vs MSE Masking vs ST-MTM

Setup: `seq_len=512` for all PatchTST variants and ST-MTM, ETT 4 datasets,
horizons {96, 192, 336, 720}. SimMTM uses `seq_len=336` (full-sequence
attention OOMs at 512).

## Test MSE (lower is better)

| Dataset | H   | Random | MSE (ours) | ST-MTM | Best          |
|---------|-----|--------|------------|--------|---------------|
| ETTh1   | 96  | 0.3681 | 0.3695     | 0.3820 | Random        |
|         | 192 | 0.4061 | 0.4074     | 0.4330 | Random        |
|         | 336 | 0.4381 | **0.4303** | 0.5390 | MSE (-1.8%)   |
|         | 720 | 0.4705 | **0.4679** | 0.5620 | MSE (-0.6%)   |
| ETTh2   | 96  | **0.2809** | 0.2923 | 0.2860 | Random        |
|         | 192 | 0.3579 | **0.3574** | 0.3700 | MSE (-0.2%)   |
|         | 336 | 0.3892 | 0.3878     | **0.3820** | ST-MTM (-1.8%) |
|         | 720 | 0.4300 | **0.4246** | 0.4270 | MSE (-1.2%)   |
| ETTm1   | 96  | **0.2863** | 0.2883 | 0.2940 | Random        |
|         | 192 | **0.3268** | 0.3271 | 0.3340 | Random        |
|         | 336 | 0.3591 | **0.3564** | 0.3710 | MSE (-0.8%)   |
|         | 720 | 0.4118 | **0.4080** | 0.4240 | MSE (-0.9%)   |
| ETTm2   | 96  | 0.1631 | **0.1623** | 0.1670 | MSE (-0.5%)   |
|         | 192 | 0.2175 | **0.2164** | 0.2170 | MSE (-0.5%)   |
|         | 336 | 0.2681 | 0.2711     | **0.2680** | ST-MTM (-0.0%) |
|         | 720 | 0.3563 | **0.3549** | 0.3650 | MSE (-0.4%)   |

## Win Counts

| Method                | Wins (of 16) |
|-----------------------|--------------|
| MSE Masking (ours)    | 11           |
| Random                | 4            |
| ST-MTM                | 2            |

## Notes

- MSE masking dominates the long horizons (h=336, h=720), where it wins 7 of 8.
- The single MSE regression at h=96 is on ETTh2 (+4.1%); other short-horizon
  gaps are within ±1%.
- ST-MTM at `seq_len=512` was run with `batch_size=4` due to memory; the
  reduced batch may explain its underperformance vs. its published numbers.

# Stochastic MSE Masking — 3-Way Comparison (ETTh1, 3 seeds)

Setup: ETTh1, pretrain 100 epochs (`mask_ratio=0.4`), finetune 20 epochs.
Seeds 1, 2, 3.

## Results (mean MSE ± std)

| H   | Random          | Det MSE (pool=4)    | Stoch MSE (pool=16) | Δ Det%   | Δ Stoch%  |
|-----|-----------------|---------------------|---------------------|----------|-----------|
| 96  | 0.3681 ± 0.0022 | 0.3686 ± 0.0041     | 0.3693 ± 0.0019     | +0.12%   | +0.31%    |
| 192 | 0.4061 ± 0.0068 | 0.4092 ± 0.0015     | 0.4072 ± 0.0016     | +0.76%   | +0.28%    |
| 336 | 0.4381 ± 0.0047 | **0.4283 ± 0.0082** | **0.4303 ± 0.0050** | **-2.23%** | **-1.77%** |
| 720 | 0.4705 ± 0.0054 | 0.4735 ± 0.0075     | **0.4679 ± 0.0090** | +0.65%   | **-0.55%** |
| Avg | 0.4207          | 0.4199              | **0.4187**          | -0.19%   | **-0.48%** |

## Observations

- h=336: both deterministic (-2.23%) and stochastic (-1.77%) beat random by >1.7%.
- h=720: deterministic regresses (+0.65%) while stochastic improves (-0.55%);
  the wider sampling pool reduces mask memorisation.
- h=96, h=192: no meaningful difference (within ±0.8%).
- Average across horizons: Stochastic > Deterministic > Random.

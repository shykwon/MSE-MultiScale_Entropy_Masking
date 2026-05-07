# Multi-Seed Pilot — ETTh1 (3 seeds)

Random rows: 12, MSE rows: 12 — `model_ids = [1, 2, 3]`.

## ETTh1 — 3-seed mean ± std (random vs deterministic MSE)

| H   | Random MSE        | MSE-guided MSE    | ΔMSE  | Random MAE        | MSE-guided MAE    | ΔMAE  |
|-----|-------------------|-------------------|-------|-------------------|-------------------|-------|
| 96  | 0.3681 ± 0.0022   | 0.3686 ± 0.0041   | +0.12% | 0.3971 ± 0.0020  | 0.3977 ± 0.0016   | +0.17% |
| 192 | 0.4061 ± 0.0068   | 0.4092 ± 0.0015   | +0.76% | 0.4206 ± 0.0049  | 0.4251 ± 0.0019   | +1.07% |
| 336 | 0.4381 ± 0.0047   | 0.4283 ± 0.0082   | -2.23% | 0.4425 ± 0.0028  | 0.4395 ± 0.0075   | -0.68% |
| 720 | 0.4705 ± 0.0054   | 0.4735 ± 0.0075   | +0.65% | 0.4777 ± 0.0043  | 0.4809 ± 0.0081   | +0.66% |
| Avg |                   |                   | -0.17% |                  |                   | +0.31% |

Average ΔMSE is within ±1%; the per-horizon split shows the gain
concentrated at h=336 (-2.23%). See `stochastic_summary.md` for the follow-up
sweep with `pool_factor=16`.

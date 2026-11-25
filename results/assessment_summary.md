% change in test MSE vs the baseline loss (negative = decomposed loss better), 3 seeds. `seed_noise_pct` = relative std of the baseline across seeds. A verdict is 'better'/'worse' only if all seeds agree and the mean exceeds 2x seed noise.

| dataset | horizon | comparison | seed_noise_pct | selected_pct_mse_mean | selected_pct_mse_sd | selected_seeds_better | selected_verdict | selected_pct_mae_mean | fixed_pct_mse_mean | fixed_seeds_better | fixed_verdict | fixed_pct_mae_mean | selected_betas | val_picked_test_best |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ETTh1 | 96 | DBLoss vs ArctanLoss (xPatch) | 0.36 | +0.30 | 0.02 | 0/3 | no clear difference | +2.50 | -1.37 | 3/3 | better | +1.28 | 0.2,0.2,0.2 | 0/3 |
| ETTh1 | 96 | ArctanDBLoss vs ArctanLoss (xPatch) | 0.36 | +0.19 | 0.06 | 0/3 | no clear difference | +2.28 | -1.36 | 3/3 | better | +1.14 | 0.2,0.2,0.2 | 0/3 |
| ETTh1 | 720 | DBLoss vs ArctanLoss (xPatch) | 0.30 | -1.72 | 1.48 | 3/3 | better | +0.15 | -1.66 | 3/3 | better | +0.01 | 0.8,0.2,0.8 | 2/3 |
| ETTh1 | 720 | ArctanDBLoss vs ArctanLoss (xPatch) | 0.30 | -1.61 | 1.85 | 2/3 | no clear difference | +0.28 | -1.61 | 3/3 | better | +0.04 | 0.8,0.2,0.8 | 2/3 |
| ETTh2 | 96 | DBLoss vs ArctanLoss (xPatch) | 0.72 | -1.08 | 0.52 | 3/3 | no clear difference | +0.28 | -0.45 | 2/3 | no clear difference | +0.16 | 0.8,0.8,0.8 | 3/3 |
| ETTh2 | 96 | ArctanDBLoss vs ArctanLoss (xPatch) | 0.72 | -1.01 | 0.60 | 3/3 | no clear difference | +0.31 | -0.77 | 2/3 | no clear difference | +0.01 | 0.8,0.8,0.8 | 3/3 |
| ETTh2 | 720 | DBLoss vs ArctanLoss (xPatch) | 1.12 | -3.19 | 0.67 | 3/3 | better | -1.78 | -3.05 | 3/3 | better | -1.69 | 0.5,0.8,0.8 | 2/3 |
| ETTh2 | 720 | ArctanDBLoss vs ArctanLoss (xPatch) | 1.12 | -2.87 | 1.23 | 3/3 | better | -1.62 | -3.07 | 3/3 | better | -1.72 | 0.5,0.5,0.8 | 1/3 |
| ETTm1 | 96 | DBLoss vs ArctanLoss (xPatch) | 0.38 | +1.47 | 1.18 | 0/3 | worse | +3.30 | +1.13 | 0/3 | worse | +3.76 | 0.2,0.2,0.2 | 0/3 |
| ETTm1 | 96 | ArctanDBLoss vs ArctanLoss (xPatch) | 0.38 | +1.60 | 1.11 | 0/3 | worse | +3.25 | +1.18 | 0/3 | worse | +3.75 | 0.2,0.2,0.2 | 0/3 |
| ETTm1 | 720 | DBLoss vs ArctanLoss (xPatch) | 1.27 | +0.30 | 1.46 | 2/3 | no clear difference | +2.02 | -0.40 | 2/3 | no clear difference | +1.56 | 0.2,0.5,0.5 | 0/3 |
| ETTm1 | 720 | ArctanDBLoss vs ArctanLoss (xPatch) | 1.27 | -0.12 | 1.48 | 2/3 | no clear difference | +1.76 | -0.72 | 2/3 | no clear difference | +1.34 | 0.2,0.5,0.5 | 0/3 |
| Exchange | 96 | DBLoss vs ArctanLoss (xPatch) | 0.76 | +0.11 | 0.63 | 1/3 | no clear difference | +0.17 | +0.04 | 2/3 | no clear difference | +0.09 | 0.2,0.8,0.8 | 1/3 |
| Exchange | 96 | ArctanDBLoss vs ArctanLoss (xPatch) | 0.76 | -0.09 | 0.52 | 2/3 | no clear difference | -0.08 | -0.67 | 2/3 | no clear difference | -0.35 | 0.2,0.8,0.2 | 0/3 |
| Exchange | 720 | DBLoss vs ArctanLoss (xPatch) | 1.92 | -0.64 | 0.53 | 3/3 | no clear difference | -0.31 | -1.70 | 3/3 | no clear difference | -0.83 | 0.2,0.2,0.2 | 1/3 |
| Exchange | 720 | ArctanDBLoss vs ArctanLoss (xPatch) | 1.92 | -0.78 | 0.69 | 3/3 | no clear difference | -0.38 | -1.77 | 3/3 | no clear difference | -0.90 | 0.2,0.2,0.2 | 1/3 |

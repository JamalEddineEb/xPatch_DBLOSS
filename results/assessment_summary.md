% change in test MSE vs the baseline loss (negative = decomposed loss better), 3 seeds. `seed_noise_pct` = relative std of the baseline across seeds. A verdict is 'better'/'worse' only if all seeds agree and the mean exceeds 2x seed noise.

| dataset | horizon | comparison | seed_noise_pct | selected_pct_mse_mean | selected_pct_mse_sd | selected_seeds_better | selected_verdict | selected_pct_mae_mean | fixed_pct_mse_mean | fixed_seeds_better | fixed_verdict | fixed_pct_mae_mean | selected_betas | val_picked_test_best |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ETTh1 | 96 | DBLoss vs ArctanLoss (xPatch) | 0.36 | +0.22 | 0.14 | 0/3 | no clear difference | +2.49 | -1.47 | 3/3 | better | +1.28 | 0.2,0.2,0.2 | 0/3 |
| ETTh1 | 96 | ArctanDBLoss vs ArctanLoss (xPatch) | 0.36 | +0.04 | 0.12 | 1/3 | no clear difference | +2.22 | -1.42 | 3/3 | better | +1.14 | 0.2,0.2,0.2 | 0/3 |
| ETTh1 | 720 | DBLoss vs ArctanLoss (xPatch) | 0.29 | -2.63 | 0.17 | 3/3 | better | -0.65 | -1.66 | 3/3 | better | +0.02 | 0.8,0.8,0.8 | 3/3 |
| ETTh1 | 720 | ArctanDBLoss vs ArctanLoss (xPatch) | 0.29 | -2.73 | 0.18 | 3/3 | better | -0.69 | -1.61 | 3/3 | better | +0.04 | 0.8,0.8,0.8 | 3/3 |
| ETTh2 | 96 | DBLoss vs ArctanLoss (xPatch) | 0.22 | -0.60 | 0.76 | 2/3 | no clear difference | +0.58 | -0.01 | 2/3 | no clear difference | +0.74 | 0.8,0.8,0.8 | 2/3 |
| ETTh2 | 96 | ArctanDBLoss vs ArctanLoss (xPatch) | 0.22 | -0.75 | 0.27 | 3/3 | better | +0.46 | -0.06 | 2/3 | no clear difference | +0.77 | 0.8,0.8,0.8 | 2/3 |
| ETTh2 | 720 | DBLoss vs ArctanLoss (xPatch) | 0.32 | -2.48 | 0.66 | 3/3 | better | -1.64 | -2.86 | 3/3 | better | -1.84 | 0.8,0.8,0.8 | 1/3 |
| ETTh2 | 720 | ArctanDBLoss vs ArctanLoss (xPatch) | 0.32 | -2.60 | 0.57 | 3/3 | better | -1.72 | -2.64 | 3/3 | better | -1.68 | 0.8,0.8,0.8 | 1/3 |
| ETTm1 | 96 | DBLoss vs ArctanLoss (xPatch) | 0.61 | +2.69 | 0.18 | 0/3 | worse | +4.02 | +1.27 | 0/3 | worse | +3.77 | 0.2,0.2,0.2 | 0/3 |
| ETTm1 | 96 | ArctanDBLoss vs ArctanLoss (xPatch) | 0.61 | +3.33 | 0.82 | 0/3 | worse | +4.31 | +1.27 | 0/3 | worse | +3.75 | 0.2,0.2,0.2 | 0/3 |
| ETTm1 | 720 | DBLoss vs ArctanLoss (xPatch) | 2.58 | -0.96 | 0.55 | 3/3 | no clear difference | +1.14 | -1.49 | 2/3 | no clear difference | +0.87 | 0.2,0.2,0.2 | 1/3 |
| ETTm1 | 720 | ArctanDBLoss vs ArctanLoss (xPatch) | 2.58 | -1.28 | 0.74 | 3/3 | no clear difference | +0.88 | -1.81 | 2/3 | no clear difference | +0.64 | 0.2,0.2,0.2 | 1/3 |
| Exchange | 96 | DBLoss vs ArctanLoss (xPatch) | 0.76 | +0.22 | 0.38 | 1/3 | no clear difference | +0.12 | -0.40 | 2/3 | no clear difference | -0.13 | 0.2,0.5,0.2 | 0/3 |
| Exchange | 96 | ArctanDBLoss vs ArctanLoss (xPatch) | 0.76 | -0.56 | 0.99 | 2/3 | no clear difference | -0.20 | -0.67 | 2/3 | no clear difference | -0.35 | 0.8,0.5,0.2 | 1/3 |
| Exchange | 720 | DBLoss vs ArctanLoss (xPatch) | 1.92 | -0.64 | 0.53 | 3/3 | no clear difference | -0.31 | -1.70 | 3/3 | no clear difference | -0.83 | 0.2,0.2,0.2 | 1/3 |
| Exchange | 720 | ArctanDBLoss vs ArctanLoss (xPatch) | 1.92 | -0.78 | 0.69 | 3/3 | no clear difference | -0.38 | -1.74 | 3/3 | no clear difference | -0.87 | 0.2,0.2,0.2 | 1/3 |

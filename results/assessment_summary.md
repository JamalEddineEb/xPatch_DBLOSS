% change in test MSE vs the baseline loss (negative = decomposed loss better), 3 seeds. `seed_noise_pct` = relative std of the baseline across seeds. A verdict is 'better'/'worse' only if all seeds agree and the mean exceeds 2x seed noise.

| dataset | horizon | comparison | seed_noise_pct | selected_pct_mse_mean | selected_pct_mse_sd | selected_seeds_better | selected_verdict | selected_pct_mae_mean | fixed_pct_mse_mean | fixed_seeds_better | fixed_verdict | fixed_pct_mae_mean | selected_betas | val_picked_test_best |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ETTh1 | 96 | DBLoss vs ArctanLoss (xPatch) | 0.36 | +0.30 | 0.02 | 0/3 | no clear difference | +2.52 | -1.32 | 3/3 | better | +1.29 | 0.2,0.2,0.2 | 0/3 |
| ETTh1 | 96 | ArctanDBLoss vs ArctanLoss (xPatch) | 0.36 | +0.15 | 0.09 | 0/3 | no clear difference | +2.27 | -1.37 | 3/3 | better | +1.14 | 0.2,0.2,0.2 | 0/3 |
| ETTh1 | 720 | DBLoss vs ArctanLoss (xPatch) | 0.30 | -2.64 | 0.18 | 3/3 | better | -0.66 | -1.05 | 3/3 | better | +0.39 | 0.8,0.8,0.8 | 3/3 |
| ETTh1 | 720 | ArctanDBLoss vs ArctanLoss (xPatch) | 0.30 | -2.74 | 0.18 | 3/3 | better | -0.69 | -1.26 | 3/3 | better | +0.16 | 0.8,0.8,0.8 | 2/3 |
| ETTh2 | 96 | DBLoss vs ArctanLoss (xPatch) | 0.72 | -1.21 | 0.52 | 3/3 | no clear difference | +0.17 | +0.56 | 0/3 | no clear difference | +0.73 | 0.8,0.8,0.8 | 3/3 |
| ETTh2 | 96 | ArctanDBLoss vs ArctanLoss (xPatch) | 0.72 | -1.28 | 0.58 | 3/3 | no clear difference | +0.11 | +0.06 | 1/3 | no clear difference | +0.44 | 0.8,0.8,0.8 | 3/3 |
| ETTh2 | 720 | DBLoss vs ArctanLoss (xPatch) | 1.12 | -4.36 | 1.55 | 3/3 | better | -2.56 | -0.34 | 1/3 | no clear difference | -0.67 | 0.8,0.8,0.8 | 3/3 |
| ETTh2 | 720 | ArctanDBLoss vs ArctanLoss (xPatch) | 1.12 | -4.52 | 1.37 | 3/3 | better | -2.62 | +0.76 | 2/3 | no clear difference | -0.22 | 0.8,0.8,0.8 | 3/3 |
| ETTm1 | 96 | DBLoss vs ArctanLoss (xPatch) | 0.38 | +1.77 | 1.07 | 0/3 | worse | +3.53 | +1.81 | 0/3 | worse | +4.21 | 0.2,0.2,0.2 | 0/3 |
| ETTm1 | 96 | ArctanDBLoss vs ArctanLoss (xPatch) | 0.38 | +1.60 | 1.11 | 0/3 | worse | +3.32 | +0.90 | 0/3 | worse | +3.68 | 0.2,0.2,0.2 | 0/3 |
| ETTm1 | 720 | DBLoss vs ArctanLoss (xPatch) | 1.27 | -1.56 | 1.05 | 3/3 | no clear difference | +0.47 | -3.05 | 3/3 | better | -0.42 | 0.2,0.2,0.2 | 0/3 |
| ETTm1 | 720 | ArctanDBLoss vs ArctanLoss (xPatch) | 1.27 | -1.01 | 0.28 | 3/3 | no clear difference | +0.87 | -3.11 | 3/3 | better | -0.57 | 0.2,0.2,0.2 | 0/3 |
| Exchange | 96 | DBLoss vs ArctanLoss (xPatch) | 0.76 | -0.06 | 0.68 | 2/3 | no clear difference | -0.01 | -0.22 | 2/3 | no clear difference | -0.11 | 0.2,0.5,0.2 | 0/3 |
| Exchange | 96 | ArctanDBLoss vs ArctanLoss (xPatch) | 0.76 | -0.56 | 0.99 | 2/3 | no clear difference | -0.20 | -0.54 | 2/3 | no clear difference | -0.29 | 0.8,0.5,0.2 | 1/3 |
| Exchange | 720 | DBLoss vs ArctanLoss (xPatch) | 1.92 | -1.93 | 1.42 | 3/3 | no clear difference | -1.07 | -2.88 | 3/3 | no clear difference | -1.53 | 0.2,0.2,0.2 | 0/3 |
| Exchange | 720 | ArctanDBLoss vs ArctanLoss (xPatch) | 1.92 | -1.91 | 1.43 | 3/3 | no clear difference | -1.04 | -1.64 | 2/3 | no clear difference | -0.82 | 0.2,0.2,0.2 | 1/3 |

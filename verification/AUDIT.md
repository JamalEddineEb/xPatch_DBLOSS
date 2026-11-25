# Independent repository review

Scope: supplied xpatch-integration snapshot. No original experimental data or raw test reports are included; no full retraining was performed. Existing results and model/loss source are preserved.

## Findings
- `ts_benchmark/baselines/utils.py`: ArctanDBLoss adds horizon weighting and omits DBLoss's detached trend rescaling. A controlled ablation should isolate these changes.
- `ts_benchmark/baselines/xPatch/models/xPatch.py`: `configs.alpha` also controls input decomposition in the model. In the supplied runner, tuned alpha is passed via the shared configuration to both model preprocessing and loss decomposition. The partner reports leaving the original ArctanLoss baseline at its defaults and intending to tune only the alternative losses; historical run settings have not been independently reconstructed. Future loss-only tests should hold model alpha fixed and use a separate loss alpha.
- `scripts/analyze_sensitivity.py` selects minimum MSE from test reports (and includes fallback baseline values). The partner reported that tuning probably used test data. Treat these comparisons as exploratory and potentially optimistically biased; validation-only selection was not established.
- `config/rolling_forecast_config.json`: default seed 2021, deterministic mode efficient. The partner reported on November 24, 2026 that there was one run per dataset/horizon configuration; the actual seed of each historical run has not been independently verified.
- `figures/statistical_significance/statistical_significance_summary.csv`: 17/20 DM tests are not significant at nominal 5%; 3 are significant, only one favors proposed loss (ETTm1 H336 canonical, p=0.0447). No multiplicity correction claimed. Raw paired predictions unavailable for independent recalculation.
- Solar H96 tuned alpha=.08 beta=.8: MSE -6.20%, MAE +5.10%; do not claim both improve.
- Presentation landscape includes manually entered numbers. Trace each to a specific run before final submission.
- EMA closed form can underflow for high alpha and long horizons (see smoke test). No numerical fix applied to preserve historical behavior; consider a stable recurrence with parity tests separately.
- Diagnostics filenames omit alpha and seed; runs may overwrite each other. Preserve existing files and address in future experiments.

## Changes
- Multi-horizon runner defaults to current Python interpreter, with XPATCH_PYTHON override; portable hostname lookup. *(Correction 2026-11-25: this change was never made; `experiments/run_multi_horizon_evaluation.py` still hardcodes the interpreter path. The new runner `experiments/run_one.py` uses the current interpreter.)*
- Added source-level synthetic loss smoke test and captured output; added recalculated metric CSV from existing 108 summary rows. Maximum MSE percentage discrepancy: approximately 1.1e-14 percentage points.
- Added project-specific reproduction instructions; retained original README and all historical figures, logs and scripts.

## Next steps
Obtain dataset, raw test reports and paired predictions; use validation-based tuning, an untouched test set where feasible, and multiple seeds in future work. Run fixed-model-alpha ablation with/without time weighting and trend rescaling, and repeat with multiple seeds. Do not use test set to select hyperparameters.

# Presentation update — limitations and future work

## Add to conclusion slide
- Exploratory alpha/beta tuning likely used test data; results may be optimistic.
- One run per dataset/horizon configuration; seed-to-seed variability is unknown.
- Shared alpha in the supplied implementation can affect model and loss decomposition.
- Future work: validation-based tuning, multiple seeds, untouched test data where feasible, and separate model/loss alpha.

## Replacement closing script (approximately 45 seconds)
Our experiments suggest that ArctanDBLoss can reduce forecasting error in some configurations, but it does not always outperform the original loss. The results depend on the dataset, forecasting horizon, and parameter settings. These findings are exploratory because we used one run per configuration and our tuning likely used test data. Also, the supplied implementation shares alpha between the model and loss decomposition. Future work should separate those parameters, tune on validation data, and repeat experiments using multiple seeds. Thank you for listening. We are happy to answer any questions.

## If asked whether results are conclusive
No. The reported results describe the tested configurations. Independent test evaluation and repeated runs are needed for stronger conclusions. No additional training was performed during this review.

## Sources
- Partner clarification, November 24, 2026.
- `ts_benchmark/baselines/deep_forecasting_model_base.py` (loss construction).
- `ts_benchmark/baselines/xPatch/models/xPatch.py` (model decomposition).
- https://scikit-learn.org/stable/common_pitfalls.html#data-leakage
- https://docs.pytorch.org/docs/stable/notes/randomness.html

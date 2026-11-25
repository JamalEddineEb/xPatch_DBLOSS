# xPatch loss experiments — reproduction guide

> **Superseded (2026-11-25).** The figures and summary CSV referenced below were removed because they mixed runs from different code versions and contained hand-entered numbers. See the "Reproducing everything" section of the top-level README.md. `check_losses.py` is still valid.

Run commands from repository root. Original upstream installation instructions remain in README.md. Use a compatible Python environment and install requirements-docker.txt; download datasets using the original README link into dataset/. Full benchmark needs dependencies and a suitable GPU environment.

## Review without retraining

- `figures/presentation/`: presentation figures.
- `figures/multi_horizon/multi_horizon_all_results.csv`: existing summary results.
- `verification/recalculated_metrics.csv`: independently recalculated percentages from the supplied summary (not new model results).
- `verification/AUDIT.md`: findings and limitations.

With PyTorch installed, run `python verification/check_losses.py` for synthetic forward/backward checks. Nonfinite cases are reported, not silently fixed.

## Reproduce a benchmark (GPU)

`python experiments/run_multi_horizon_evaluation.py --dataset ETTh1 --horizons 96 --gpu 0`

Use a separate working copy to avoid overwriting existing result summaries. The runner can reuse existing reports; check provenance before comparing. The historical SLURM scripts retain cluster-specific settings and are not portable without editing. Full training has not been verified in this review.

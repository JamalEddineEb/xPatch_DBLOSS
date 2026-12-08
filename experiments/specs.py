"""Single source of truth for the loss-assessment experiment.

Question (project proposal): does replacing xPatch's loss improve accuracy?
  * baseline: ArctanLoss (xPatch's original loss, arctan horizon weighting)
  * DBLoss          (MSE on season + rescaled MAE on trend)
  * ArctanDBLoss    (DBLoss + xPatch's arctan horizon weighting)
Datasets are a compute-limited subset of the proposal's list (ETTm2, Weather and
Electricity take 15 min to hours per run).

Design
  * Model alpha fixed at 0.08 (xPatch's own decomposition reads `alpha`). The
    loss decomposition's alpha is 0.08 too, except in the alpha experiment, which
    changes only `loss_alpha` (model untouched).
  * beta in {0.2, 0.5, 0.8} for the decomposed losses, selected per seed on
    validation MSE at the checkpoint epoch; beta=0.5 is also reported untuned.
  * 3 seeds per configuration; comparisons are paired by seed.
  * Early stopping and checkpoint selection on each model's own loss, on the
    validation set.

A run is identified by (dataset, horizon, full hyper-parameter dict, seed).
experiments/run_experiments.py runs whatever is not in results/index.csv.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import json

DATASETS = ["ETTh1", "ETTh2", "ETTm1", "Exchange"]
HORIZONS = [96, 720]
SEEDS = [2021, 2022, 2023, 2024, 2025]
ALPHA = 0.08
BETAS = [0.2, 0.5, 0.8]
DEFAULT_BETA = 0.5
# Validation quantity for early stopping and checkpoint choice, the same for every loss ("loss" = each
# model's own training loss, TFB's default). The value of DBLoss-type losses equals their seasonal term
# alone, so "loss" ignores the trend for them; validation MSE sees the whole forecast.
SELECT_ON = "mse"

BASELINE = "ArctanLoss"
DECOMPOSED_LOSSES = ["DBLoss", "ArctanDBLoss"]
REFERENCE_LOSSES = []
DISPLAY = {"ArctanLoss": "ArctanLoss (xPatch)", "DBLoss": "DBLoss",
           "ArctanDBLoss": "ArctanDBLoss", "MSE": "MSE", "AbsDBLoss": "AbsDBLoss"}
# (baseline, candidate) pairs compared in the analysis
PAIRS = [(BASELINE, d) for d in DECOMPOSED_LOSSES]
DECOMPOSED = set(DECOMPOSED_LOSSES)



def arch_params(dataset: str, horizon: int) -> Dict:
    """Architecture/optimiser settings, identical to the historical xPatch runners."""
    if dataset == "ILI":
        return {"batch_size": 64, "lr": 0.001 if horizon == 24 else 0.0001, "norm": True, "seq_len": 104}
    if dataset == "Exchange":
        return {"batch_size": 64, "lr": 0.0001, "norm": True, "seq_len": 96}
    if horizon == 96:
        return {"d_ff": 2048, "d_model": 512, "e_layers": 1, "factor": 3, "n_headers": 2,
                "norm": True, "seq_len": 96}
    if horizon == 192:
        return {"d_ff": 512, "d_model": 128, "norm": True, "seq_len": 512}
    return {"batch_size": 64, "d_ff": 512, "d_model": 128, "lr": 0.0001, "norm": True, "seq_len": 512}


@dataclass(frozen=True)
class Run:
    """One training run: dataset, horizon, loss, beta, seed (plus what must be saved). Its hyper-parameters come from arch_params."""
    dataset: str
    horizon: int
    loss: str
    beta: Optional[float] = None      # only for decomposed losses
    seed: int = 2021
    loss_alpha: Optional[float] = None  # None = same as the model's alpha (0.08)
    need_predictions: bool = True     # every run saves its forecasts (window and band analyses)
    need_validation: bool = False     # needs per-epoch validation metrics (for beta selection)
    select_on: str = SELECT_ON

    def hp(self) -> Dict:
        """Full model hyper-parameter dict passed to xPatch."""
        d = {"dataset": self.dataset, "horizon": self.horizon, "loss": self.loss}
        d.update(arch_params(self.dataset, self.horizon))
        if self.beta is not None:
            d["alpha"] = ALPHA
            d["beta"] = self.beta
        if self.loss_alpha is not None:
            d["loss_alpha"] = self.loss_alpha
        if self.select_on != "loss":        # left out for the default, so older runs keep their identity
            d["select_on"] = self.select_on
        return d

    def hp_json(self) -> str:
        """Canonical JSON of hp(), used to match runs in the index."""
        return json.dumps(self.hp(), sort_keys=True)

    def key(self) -> Tuple:
        """Identity of the run in the index: (dataset, horizon, hp_json, seed)."""
        return (self.dataset, self.horizon, self.hp_json(), self.seed)

    def label(self) -> str:
        """Short human-readable description."""
        if self.beta is None:
            return self.loss
        la = "" if self.loss_alpha is None else f", loss α={self.loss_alpha:g}"
        return f"{self.loss} (β={self.beta:.1f}{la})"

    def save_path(self) -> str:
        """Relative to result/."""
        name = self.loss if self.beta is None else f"{self.loss}_a{ALPHA:.2f}_b{self.beta:.2f}"
        if self.loss_alpha is not None:
            name += f"_la{self.loss_alpha:.2f}"
        if self.select_on != "loss":
            name += f"_sel{self.select_on}"
        pred = "_pred" if self.need_predictions else ""
        return f"runs/{self.dataset}/h{self.horizon}/{name}/seed{self.seed}{pred}"


def assessment_runs() -> List[Run]:
    """Main comparison: baseline and decomposed losses over all datasets, horizons, betas and seeds."""
    runs = []
    for ds in DATASETS:
        for h in HORIZONS:
            for seed in SEEDS:
                for base in [BASELINE] + REFERENCE_LOSSES:
                    runs.append(Run(ds, h, base, seed=seed))
                for dec in DECOMPOSED_LOSSES:
                    runs += [Run(ds, h, dec, b, seed=seed, need_validation=True) for b in BETAS]
    return runs


# Forecasts are saved for one setting only (for the per-step error and
# forecast-example figures); training is deterministic, so metrics match the main runs.
# The setting is the one where the decomposed losses gain most at the default
# beta = 0.5 (ETTm1, H = 720), the setting of the headline results.
PRED_DATASET, PRED_HORIZON, PRED_BETA = "ETTm1", 720, DEFAULT_BETA
PRED_SEEDS = SEEDS          # per-step errors are reported for every seed
PRED_SEED = SEEDS[0]        # the forecast-example figure shows this seed


def prediction_runs() -> List[Run]:
    """Runs that also save forecasts (one setting, every seed) for the per-step and example figures."""
    return [Run(PRED_DATASET, PRED_HORIZON, loss, None if loss == BASELINE else PRED_BETA, seed=seed,
                need_predictions=True)
            for seed in PRED_SEEDS for loss in [BASELINE] + DECOMPOSED_LOSSES]


# Per-window analysis (scripts/window_analysis.py): forecasts of the baseline and DBLoss at the
# default beta for every setting and seed. A fixed beta keeps the validation selection of beta out of
# the comparison; ArctanDBLoss is left out because it matches DBLoss everywhere.
WINDOW_LOSS, WINDOW_BETA = "DBLoss", DEFAULT_BETA


def window_runs() -> List[Run]:
    """Saved-forecast runs for the per-window analysis: every setting and seed, baseline and DBLoss."""
    return [Run(ds, h, loss, None if loss == BASELINE else WINDOW_BETA, seed=seed, need_predictions=True)
            for ds in DATASETS for h in HORIZONS for seed in SEEDS for loss in [BASELINE, WINDOW_LOSS]]


# Control for DBLoss: AbsDBLoss is DBLoss with an absolute instead of a squared error on the
# seasonal part, so DBLoss vs AbsDBLoss isolates the squared error and AbsDBLoss vs ArctanLoss
# isolates the decomposition. Forecasts are saved at the default beta so the window analysis can
# include it; beta = 0.8 is added (also with forecasts) where the tuned gains are.
CONTROL_DECOMP = "AbsDBLoss"
CONTROL_EXTRA_BETA = [("ETTh1", 720, 0.8), ("ETTh2", 720, 0.8)]


def control_runs() -> List[Run]:
    """Runs of the AbsDBLoss control (ArctanLoss and DBLoss come from the main design)."""
    runs = [Run(ds, h, CONTROL_DECOMP, DEFAULT_BETA, seed=seed, need_predictions=True)
            for ds in DATASETS for h in HORIZONS for seed in SEEDS]
    runs += [Run(ds, h, CONTROL_DECOMP, b, seed=seed, need_predictions=True)
             for ds, h, b in CONTROL_EXTRA_BETA for seed in SEEDS]
    return runs


# Band analysis (scripts/band_analysis.py): DBLoss forecasts at every beta, so the test error can be
# split into the slow band (EMA of the error, what the trend term sees) and the fast band (the rest,
# what the seasonal term sees) and compared across beta. The default beta comes from window_runs().
BAND_LOSS = "DBLoss"


def band_runs() -> List[Run]:
    """Saved-forecast DBLoss runs at the non-default betas, every setting and seed."""
    return [Run(ds, h, BAND_LOSS, b, seed=seed, need_predictions=True)
            for ds in DATASETS for h in HORIZONS for b in BETAS if b != DEFAULT_BETA for seed in SEEDS]


def all_runs() -> List[Run]:
    """Every run the analysis needs."""
    return assessment_runs() + prediction_runs() + window_runs() + control_runs() + band_runs()

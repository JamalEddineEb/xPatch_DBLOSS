"""Look up spec'd runs (experiments/specs.py) in results/index.csv.

A run matches when dataset, horizon, the full hyper-parameter dict and the seed
are identical.
"""

import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from experiments.specs import Run  # noqa: E402

INDEX_PATH = PROJECT_ROOT / "results" / "index.csv"


class Results:
    """Index of current-code runs, queried with experiments.specs.Run objects."""
    def __init__(self, index_path: Path = INDEX_PATH, require: bool = True):
        if index_path.exists():
            df = pd.read_csv(index_path)
        elif require:
            sys.exit(f"{index_path} not found; run scripts/index_results.py first.")
        else:   # nothing has been run yet
            df = pd.DataFrame(columns=["dataset", "horizon", "hp_json", "seed", "has_predictions",
                                       "val_mse_ckpt", "created_utc", "mse_norm", "mae_norm", "fit_time_s", "path"])
        self.all = df
        self.df = df.copy()
        self._groups = {k: g for k, g in self.df.groupby(["dataset", "horizon", "hp_json", "seed"])}
        self.missing = []  # runs requested by figures but not found

    def rows(self, run: Run) -> pd.DataFrame:
        """All indexed runs matching `run` exactly (may be empty)."""
        return self._groups.get(run.key(), self.df.iloc[0:0])

    def find(self, run: Run, need_predictions: Optional[bool] = None) -> Optional[pd.Series]:
        """Most recent matching run, or None. Records misses in self.missing."""
        need = run.need_predictions if need_predictions is None else need_predictions
        rows = self.rows(run)
        if need:
            rows = rows[rows.has_predictions]
        if run.need_validation:
            rows = rows[rows.val_mse_ckpt.notna()]
        if rows.empty:
            self.missing.append(run)
            return None
        return rows.sort_values("created_utc").iloc[-1]

    def mse(self, run: Run) -> float:
        """Normalized test MSE of `run` (NaN if missing)."""
        r = self.find(run, need_predictions=False)
        return np.nan if r is None else float(r.mse_norm)

    def mae(self, run: Run) -> float:
        """Normalized test MAE of `run` (NaN if missing)."""
        r = self.find(run, need_predictions=False)
        return np.nan if r is None else float(r.mae_norm)

    def archive(self, run: Run) -> Optional[Path]:
        """Path to a result archive of `run` that contains saved forecasts, or None."""
        r = self.find(run, need_predictions=True)
        return None if r is None else PROJECT_ROOT / r.path

    def report_missing(self, what: str):
        """Print the runs requested since the last call that were not found, then reset."""
        uniq = {r.key(): r for r in self.missing}
        if uniq:
            print(f"[{what}] {len(uniq)} required run(s) missing - shown as gaps:")
            for r in uniq.values():
                print(f"    {r.dataset} H{r.horizon} {r.label()}{' [needs predictions]' if r.need_predictions else ''}")
        self.missing = []


def pct(new: float, base: float) -> float:
    """Relative change of `new` vs `base`, in percent (negative = lower error)."""
    return (new - base) / base * 100.0

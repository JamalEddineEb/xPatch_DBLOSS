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
        if need:   # astype: in an empty index the column is of object dtype and would select columns
            rows = rows[rows.has_predictions.astype(bool)]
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


TAB_DIR = PROJECT_ROOT / "results" / "tables"
FIG_DIR = PROJECT_ROOT / "figures"


def plot_style():
    """matplotlib.pyplot with the style shared by every figure (imported lazily: the runner does not need it)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.size": 9.5, "axes.titlesize": 10.5, "axes.titleweight": "bold",
        "axes.edgecolor": "#999999", "axes.labelcolor": "#666666", "xtick.color": "#666666",
        "ytick.color": "#666666", "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.color": "#e6e6e6", "axes.axisbelow": True, "legend.frameon": False,
        "savefig.dpi": 300, "savefig.bbox": "tight"})
    return plt


def save_figure(fig, name: str, note: str = None):
    """Save `fig` as figures/<name>.png and .pdf, with an optional footnote, and close it."""
    import matplotlib.pyplot as plt
    if note:
        fig.text(0.01, -0.02, note, fontsize="small", color="#666666", ha="left", va="top")
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"{name}.{ext}")
    plt.close(fig)


def pct(new: float, base: float) -> float:
    """Relative change of `new` vs `base`, in percent (negative = lower error)."""
    return (new - base) / base * 100.0


ALPHA_TEST = 0.05   # two-sided


def paired_test(d) -> dict:
    """Decision rule for every comparison: two-sided paired t-test on the per-seed % differences d
    (candidate vs reference, same seed; negative = candidate better), alpha = ALPHA_TEST.

    Returns n, mean, 95% interval of the mean (t-based), t, p and the verdict: 'better' / 'worse' if
    p < alpha, 'no clear difference' otherwise, 'incomplete (k/n seeds)' if a seed is missing."""
    from scipy import stats
    d = np.asarray(d, dtype=float)
    n_all = len(d)
    d = d[np.isfinite(d)]
    n = len(d)
    out = {"n": n, "mean": np.nan, "ci_lo": np.nan, "ci_hi": np.nan, "t": np.nan, "p": np.nan,
           "verdict": f"incomplete ({n}/{n_all} seeds)"}
    if n < 2:
        return out
    m, se = d.mean(), d.std(ddof=1) / np.sqrt(n)
    q = stats.t.ppf(1 - ALPHA_TEST / 2, n - 1)
    if se > 0:
        t = m / se
        p = 2 * stats.t.sf(abs(t), n - 1)
    elif abs(m) < 1e-9:      # identical on every seed (e.g. the chosen beta is the default on all seeds)
        t, p = 0.0, 1.0
    else:                    # the same nonzero difference on every seed
        t, p = np.sign(m) * np.inf, 0.0
    out.update(mean=m, ci_lo=m - q * se, ci_hi=m + q * se, t=t, p=p)
    if n == n_all:
        out["verdict"] = ("better" if m < 0 else "worse") if p < ALPHA_TEST else "no clear difference"
    return out

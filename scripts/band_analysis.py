"""How the seasonal weight beta changes DBLoss's test error, split by speed and into level and shape.

    python scripts/index_results.py && python scripts/band_analysis.py

Needs the saved forecasts of every ArctanLoss and DBLoss run (result/runs/...) and the datasets
(dataset/forecasting/). Reads ~1 GB per run for the long-horizon ETTm1 settings, one run at a time.

The forecast error e = (forecast - truth) / training sd of each test window is split two ways.

  Bands (what each DBLoss term sees). With the EMA of the loss (alpha = specs.ALPHA):
      slow band  EMA(e)        = EMA(forecast) - EMA(truth), the error of the trend term
      fast band  e - EMA(e)    the error of the seasonal term
  The two band MSEs do not add up to the total MSE (the bands are not orthogonal), so they are compared
  only across losses and beta, each with itself.

  Level / shape (adds up exactly): per window and channel,
      level  mean_t(e)^2,   shape  mean_t((e - mean_t e)^2),   MSE = level + shape.

For every setting, beta and seed, each quantity of DBLoss is compared with ArctanLoss (same seed), with
the decision rule of the main results (two-sided paired t-test on the per-seed % changes, alpha = 0.05)
and the 95% interval of the mean change.

Outputs (labels of report/report.tex in brackets)
  results/tables/band_errors.csv       per setting, beta, seed and loss: total, slow, fast, level, shape
  results/tables/band_change.csv       change of DBLoss vs ArctanLoss per quantity      [sec:beta, sec:discussion]
  figures/result_beta_bands.{png,pdf}  slow- and fast-band change vs beta, every setting [fig:bands]
"""

import argparse
import base64
import csv
import gc
import io
import json
import pickle
import sys
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from results_lib import PROJECT_ROOT, TAB_DIR, Results, paired_test, plot_style, save_figure  # noqa: E402
from experiments import specs  # noqa: E402
from experiments.specs import Run  # noqa: E402

LOSS = specs.BAND_LOSS
QUANTITIES = ["total", "slow", "fast", "level", "shape"]


def load_predictions(path: Path, horizon: int):
    """Return (actual, predicted) arrays [windows, horizon, channels] from an archive saved with predictions."""
    def dec(cell):
        """Decode one base64-pickled array from the archive."""
        a = np.asarray(pickle.loads(base64.b64decode(cell)), dtype=np.float32)
        a = a[0] if a.ndim == 4 and a.shape[0] == 1 else a
        if a.ndim != 3 or a.shape[1] != horizon:
            raise ValueError(f"unexpected prediction shape {a.shape} in {path}")
        return a

    # The archive holds a one-row CSV whose cells are base64 pickles (~0.9 GB for ETTm1 H720);
    # pandas cannot parse cells that large, so read it with the csv module and decode one cell at a time.
    csv.field_size_limit(sys.maxsize)
    with tarfile.open(path, "r:gz") as tar:
        m = tar.next()
        while not m.name.endswith(".csv"):
            m = tar.next()
        reader = csv.reader(io.TextIOWrapper(tar.extractfile(m), encoding="utf-8", newline=""))
        header = next(reader)
        row = next(reader)
    i_act, i_pred = header.index("actual_data"), header.index("inference_data")
    act = dec(row[i_act])
    row[i_act] = None
    pred = dec(row[i_pred])
    return act, pred


def train_sd(ds: str) -> np.ndarray:
    """Per-channel standard deviation of the training part of the series, on the benchmark's split.

    TFB fits its metric scaler on the first train_ratio_in_tv of the first tv_ratio of the series, so
    dividing errors by these values reproduces the benchmark's normalized MSE (mse_norm)."""
    from ts_benchmark.data.utils import read_data
    data_dir = PROJECT_ROOT / "dataset" / "forecasting"
    cfg = json.loads((PROJECT_ROOT / "config" / "rolling_forecast_config.json").read_text())
    args = cfg["evaluation_config"]["strategy_args"]
    name = f"{ds}.csv"
    meta = pd.read_csv(data_dir / "FORECAST_META.csv").set_index("file_name")
    tv = int(args["tv_ratio"] * int(meta.loc[name, "length"]))
    ratios = args["train_ratio_in_tv"]
    train = int(tv * ratios.get(name, ratios["__default__"]))
    X = read_data(str(data_dir / name)).values.astype(np.float64)
    return pd.DataFrame(X[:train]).std().values


def ema(x: np.ndarray, alpha: float) -> np.ndarray:
    """EMA along axis 1 of [n, L, C]: T_1 = x_1, T_t = alpha x_t + (1 - alpha) T_{t-1} (as DBLoss)."""
    out = np.empty_like(x)
    out[:, 0] = x[:, 0]
    for t in range(1, x.shape[1]):
        out[:, t] = alpha * x[:, t] + (1 - alpha) * out[:, t - 1]
    return out


def run_of(ds, h, beta, seed):
    """Saved-forecast run of ArctanLoss (beta None) or DBLoss at beta."""
    loss = specs.BASELINE if beta is None else LOSS
    return Run(ds, h, loss, beta, seed=seed, need_predictions=True)


def errors(R, ds, h, beta, seed, sd):
    """Scaled forecast error [n, H, C] of one run, or None if its forecasts are missing."""
    p = R.archive(run_of(ds, h, beta, seed))
    if p is None:
        print(f"  {ds} H{h} beta={beta} seed {seed}: forecasts missing")
        return None
    act, pred = load_predictions(p, h)
    return (pred - act) / sd


def split(e):
    """The five quantities of one run, each a mean over windows, steps and channels."""
    e = e.astype(np.float64)
    slow = ema(e, specs.ALPHA)
    m = e.mean(1, keepdims=True)
    out = {"total": float((e ** 2).mean()), "slow": float((slow ** 2).mean()),
           "fast": float(((e - slow) ** 2).mean()), "level": float((m ** 2).mean()),
           "shape": float(((e - m) ** 2).mean())}
    return out


def setting_rows(R, ds, h):
    """Rows of band_errors.csv for one setting."""
    sd = train_sd(ds).astype(np.float32)
    rows = []
    for seed in specs.SEEDS:
        for beta in [None] + specs.BETAS:
            e = errors(R, ds, h, beta, seed, sd)
            if e is None:
                continue
            rows.append({"dataset": ds, "horizon": h, "loss": specs.BASELINE if beta is None else LOSS,
                         "beta": beta, "seed": seed, **split(e)})
            del e
            gc.collect()
    return rows


def change_table(err: pd.DataFrame) -> pd.DataFrame:
    """DBLoss vs ArctanLoss per quantity: % change of its own value (bands) and, for level and shape, also
    the change as % of ArctanLoss's total MSE, which sums to the total change."""
    out = []
    base = err[err.loss == specs.BASELINE].set_index(["dataset", "horizon", "seed"])
    cand = err[err.loss == LOSS]
    for (ds, h, beta), g in cand.groupby(["dataset", "horizon", "beta"]):
        b = base.loc[(ds, h)]
        g = g.set_index("seed")
        seeds = [s for s in g.index if s in b.index]
        if len(seeds) < len(specs.SEEDS):
            continue
        for q in QUANTITIES:
            bq, cq = b.loc[seeds, q].values, g.loc[seeds, q].values
            pct = 100 * (cq - bq) / bq
            noise = 100 * bq.std(ddof=1) / bq.mean()
            noise_c = 100 * cq.std(ddof=1) / cq.mean()
            t = paired_test(pct)
            row = {"dataset": ds, "horizon": h, "beta": beta, "quantity": q,
                   "pct_mean": pct.mean(), "ci_lo": t["ci_lo"], "ci_hi": t["ci_hi"], "t": t["t"], "p": t["p"],
                   "pct_min": pct.min(), "pct_max": pct.max(),
                   "seed_noise_pct": noise, "seed_noise_dbloss_pct": noise_c, "verdict": t["verdict"],
                   "share_of_total_mse_pct": np.nan}
            if q in ("level", "shape"):
                row["share_of_total_mse_pct"] = float(np.mean(100 * (cq - bq) / b.loc[seeds, "total"].values))
            out.append(row)
    return pd.DataFrame(out)


def fig_bands(chg: pd.DataFrame, settings):
    """Slow- and fast-band change vs ArctanLoss against beta, one panel per setting."""
    plt = plot_style()
    n = len(settings)
    cols = min(4, n)
    rows_ = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows_, cols, figsize=(3.3 * cols, 2.9 * rows_), squeeze=False)
    style = {"slow": ("#257de0", "slow band, EMA(e): trend term"),
             "fast": ("#f47230", "fast band, e − EMA(e): seasonal term"),
             "total": ("#191919", "total MSE")}
    for ax, (ds, h) in zip(axes.flat, settings):
        sub = chg[(chg.dataset == ds) & (chg.horizon == h)]
        for q, (c, lab) in style.items():
            s = sub[sub.quantity == q].sort_values("beta")
            if s.empty:
                continue
            ls = "--" if q == "total" else "-"
            ax.fill_between(s.beta, s.ci_lo, s.ci_hi, color=c, alpha=0.15, lw=0)
            ax.plot(s.beta, s.pct_mean, color=c, lw=2 if q != "total" else 1.4, ls=ls, marker="o", ms=4, label=lab)
        ax.axhline(0, color="#666666", lw=1)
        ax.set_title(f"{ds} H{h}")
        ax.set_xticks(specs.BETAS)
        ax.set_xlabel("β (seasonal weight)")
    for ax in axes.flat[n:]:
        ax.axis("off")
    for ax in axes[:, 0]:
        ax.set_ylabel(f"% change vs {specs.BASELINE}")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.04), fontsize="small")
    fig.tight_layout()
    save_figure(fig, "result_beta_bands",
          f"DBLoss vs {specs.BASELINE}, same seed. Line: mean of {len(specs.SEEDS)} seeds; band: 95% interval of the mean (paired t). "
          f"Each band's MSE is compared with itself; the two do not add up to the total.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--settings", nargs="*", help="DATASET:HORIZON, default all (the figure needs all)")
    args = ap.parse_args()
    settings = ([(s.split(":")[0], int(s.split(":")[1])) for s in args.settings] if args.settings
                else [(ds, h) for ds in specs.DATASETS for h in specs.HORIZONS])
    R = Results()
    rows = []
    for ds, h in settings:
        rows += setting_rows(R, ds, h)
        gc.collect()
        print(f"  {ds} H{h} done")
    err = pd.DataFrame(rows)
    chg = change_table(err)
    suffix = "" if not args.settings else "_" + "_".join(f"{d}{h}" for d, h in settings)
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    err.to_csv(TAB_DIR / f"band_errors{suffix}.csv", index=False)
    chg.to_csv(TAB_DIR / f"band_change{suffix}.csv", index=False)
    if not args.settings:
        fig_bands(chg, settings)
    with pd.option_context("display.width", 200, "display.max_rows", 500):
        print(chg.round(2).to_string(index=False))


if __name__ == "__main__":
    main()

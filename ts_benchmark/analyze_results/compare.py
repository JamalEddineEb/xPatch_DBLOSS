"""Loss comparison: tables and figures from the metric reports."""
from __future__ import annotations

import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm

from . import config
from .load import discover_runs, metrics_frame
from .style import apply_style, save


def _ordered(items, order):
    return [x for x in order if x in set(items)]


def report_coverage(df: pd.DataFrame) -> None:
    """Print which (dataset, horizon, loss) combinations are missing."""
    missing = []
    for ds in config.DATASETS:
        for h in config.HORIZONS:
            for loss in config.LOSSES:
                hit = df[(df.dataset == ds) & (df.horizon == h) & (df.loss == loss)]
                if hit.empty:
                    missing.append((ds, h, loss))
    total = len(config.DATASETS) * len(config.HORIZONS) * len(config.LOSSES)
    print(f"Coverage: {total - len(missing)}/{total} runs found")
    for ds, h, loss in missing:
        print(f"  missing: {loss:13s} {ds:12s} H={h}")


def metric_tables(df: pd.DataFrame, metrics: list[str]) -> None:
    """Per-setting table, per-dataset average, and mean rank / win count per loss."""
    losses = _ordered(df.loss.unique(), config.LOSSES)
    config.OUT_DIR.mkdir(parents=True, exist_ok=True)

    per_setting = df.pivot_table(index=["dataset", "horizon"], columns="loss", values=metrics)
    per_setting = per_setting.reindex(columns=losses, level=1)
    per_setting.to_csv(config.OUT_DIR / "metrics_per_setting.csv")

    per_dataset = df.groupby(["dataset", "loss"])[metrics].mean().unstack("loss")
    per_dataset.to_csv(config.OUT_DIR / "metrics_per_dataset.csv")

    for metric in metrics:
        wide = df.pivot_table(index=["dataset", "horizon"], columns="loss", values=metric)
        wide = wide.reindex(columns=losses).dropna()      # settings where every loss has a result
        ranks = wide.rank(axis=1, method="min")
        summary = pd.DataFrame({
            "mean_rank": ranks.mean(),
            "wins": (ranks == 1).sum(),
            "settings": len(wide),
        }).sort_values("mean_rank")
        summary.to_csv(config.OUT_DIR / f"ranking_{metric}.csv")
        print(f"\n{metric}: ranking over {len(wide)} complete settings (lower is better)")
        print(summary.to_string(float_format=lambda v: f"{v:.3f}"))


def plot_metric_bars(df: pd.DataFrame, metric: str) -> None:
    datasets = _ordered(df.dataset.unique(), config.DATASETS)
    losses = _ordered(df.loss.unique(), config.LOSSES)
    horizons = _ordered(df.horizon.unique(), config.HORIZONS)
    ncols = min(4, len(datasets))
    nrows = math.ceil(len(datasets) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.4 * ncols, 2.8 * nrows), squeeze=False)

    width = 0.8 / len(losses)
    x = np.arange(len(horizons))
    for ax, ds in zip(axes.flat, datasets):
        sub = df[df.dataset == ds]
        for j, loss in enumerate(losses):
            vals = [sub[(sub.loss == loss) & (sub.horizon == h)][metric].mean() for h in horizons]
            ax.bar(x + (j - (len(losses) - 1) / 2) * width, vals, width,
                   color=config.COLORS[loss], label=config.LABELS[loss])
        ax.set_title(ds)
        ax.set_xticks(x, [str(h) for h in horizons])
        ax.set_xlabel("Horizon")
        ax.set_ylabel(metric.upper())
    for ax in list(axes.flat)[len(datasets):]:
        ax.axis("off")

    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(losses), bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout()
    save(fig, f"compare_bars_{metric}")


def plot_relative_heatmap(df: pd.DataFrame, metric: str) -> None:
    """% change of each loss vs the baseline loss. Negative = better than the baseline."""
    base = config.BASELINE
    others = [l for l in _ordered(df.loss.unique(), config.LOSSES) if l != base]
    datasets = _ordered(df.dataset.unique(), config.DATASETS)
    horizons = _ordered(df.horizon.unique(), config.HORIZONS)
    if base not in set(df.loss) or not others:
        print(f"Skipping heatmap for {metric}: need baseline '{base}' and at least one other loss.")
        return

    def cell(loss, ds, h):
        a = df[(df.loss == loss) & (df.dataset == ds) & (df.horizon == h)][metric]
        b = df[(df.loss == base) & (df.dataset == ds) & (df.horizon == h)][metric]
        if a.empty or b.empty:
            return np.nan
        return 100.0 * (a.iloc[0] - b.iloc[0]) / b.iloc[0]

    grids = {l: np.array([[cell(l, ds, h) for h in horizons] for ds in datasets]) for l in others}
    vmax = np.nanmax([np.nanmax(np.abs(g)) for g in grids.values()])
    vmax = vmax if np.isfinite(vmax) and vmax > 0 else 1.0
    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)

    fig, axes = plt.subplots(1, len(others), figsize=(4.2 * len(others) + 1.2, 0.45 * len(datasets) + 1.8),
                             squeeze=False)
    for ax, loss in zip(axes[0], others):
        g = grids[loss]
        im = ax.imshow(g, cmap="RdYlGn_r", norm=norm, aspect="auto")
        ax.set_xticks(range(len(horizons)), [str(h) for h in horizons])
        ax.set_yticks(range(len(datasets)), datasets)
        ax.set_xlabel("Horizon")
        ax.set_title(f"{config.LABELS[loss]}\nvs {config.LABELS[base]}")
        ax.grid(False)
        for i in range(g.shape[0]):
            for j in range(g.shape[1]):
                if np.isfinite(g[i, j]):
                    ax.text(j, i, f"{g[i, j]:+.1f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=axes.ravel().tolist(), label=f"% change in {metric.upper()} (negative = better)")
    save(fig, f"compare_relative_{metric}")


def run(metrics: list[str]) -> None:
    apply_style()
    df = metrics_frame(discover_runs())
    if df.empty:
        raise SystemExit("No runs found. Check --results-dir.")
    report_coverage(df)
    metric_tables(df, metrics)
    for metric in metrics:
        plot_metric_bars(df, metric)
        plot_relative_heatmap(df, metric)

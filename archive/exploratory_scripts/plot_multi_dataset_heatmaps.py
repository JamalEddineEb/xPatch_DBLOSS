#!/usr/bin/env python3
import glob
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

def find_metric(base_dir, ds, h):
    pat = f"{base_dir}/{ds}/*test_report*.csv"
    files = glob.glob(pat)
    for f in sorted(files, reverse=True):
        try:
            df = pd.read_csv(f)
            strat = json.loads(df["strategy_args"].iloc[0])
            if strat.get("horizon") == h:
                mse = df[df["metric_name"] == "mse_norm"].iloc[0, 2]
                mae = df[df["metric_name"] == "mae_norm"].iloc[0, 2]
                return float(mse), float(mae)
        except Exception:
            pass
    return None, None

def plot_2x2_dataset_heatmaps():
    datasets = ["ETTh1", "ETTh2", "ETTm1", "ETTm2"]
    betas = ["0.50", "0.70", "0.80", "0.90"]
    losses = ["Orig DBLoss", "ArctanDBLoss"]

    fig, axes = plt.subplots(2, 2, figsize=(15, 10), dpi=300)
    fig.suptitle("Multi-Dataset Test MSE vs. Loss Type & Beta (Horizon H=96)\n[Relative to Pure Arctan Baseline: Green = Beats Baseline, Red = Worse]", 
                 fontsize=14, fontweight="bold", y=0.98)

    for idx, ds in enumerate(datasets):
        ax = axes[idx // 2, idx % 2]
        base_mse, base_mae = find_metric("result/Arctan", ds, 96)

        mse_matrix = np.full((len(losses), len(betas)), np.nan)
        diff_matrix = np.full((len(losses), len(betas)), np.nan)

        # Map out paths
        paths_map = {
            ("Orig DBLoss", "0.50"): "result/DBLoss",
            ("Orig DBLoss", "0.70"): "result/ab/BetaSweep/DBLoss_b0.70_h96" if ds == "ETTh2" else "result/ab/Beta_0.70",
            ("Orig DBLoss", "0.80"): "result/ab/DBLoss_b0.80",
            ("Orig DBLoss", "0.90"): "result/ab/BetaSweep/DBLoss_b0.90_h96" if ds == "ETTh2" else "result/ab/Beta_0.90",
            ("ArctanDBLoss", "0.50"): "result/ArctanDBLoss",
            ("ArctanDBLoss", "0.70"): "result/ab/BetaSweep/ArctanDBLoss_b0.70_h96" if ds == "ETTh2" else "result/ab/ArctanDBLoss_b0.70",
            ("ArctanDBLoss", "0.80"): "result/ab/ArctanDBLoss_b0.80",
            ("ArctanDBLoss", "0.90"): "result/ab/ArctanDBLoss_b0.90",
        }

        for i, loss in enumerate(losses):
            for j, b in enumerate(betas):
                p = paths_map.get((loss, b))
                if p:
                    m, _ = find_metric(p, ds, 96)
                    if m is not None:
                        mse_matrix[i, j] = m
                        diff_matrix[i, j] = m - base_mse

        # Diverging colormap centered at baseline diff = 0
        vbound = max(0.005, np.nanmax(np.abs(diff_matrix)))
        im = ax.imshow(diff_matrix, cmap="RdYlGn_r", vmin=-vbound, vmax=vbound, aspect="auto")

        ax.set_title(f"{ds} (H=96) | Pure Arctan Baseline MSE = {base_mse:.5f}", fontsize=11, fontweight="bold")
        ax.set_xticks(range(len(betas)))
        ax.set_xticklabels([f"β = {b}" for b in betas], fontsize=10)
        ax.set_yticks(range(len(losses)))
        ax.set_yticklabels(losses, fontsize=10, fontweight="bold")

        for i in range(len(losses)):
            for j in range(len(betas)):
                m_val = mse_matrix[i, j]
                d_val = diff_matrix[i, j]
                if not np.isnan(m_val):
                    bold = "bold" if d_val < 0 else "normal"
                    color = "white" if abs(d_val) > 0.6 * vbound else "black"
                    text = f"{m_val:.5f}\n({d_val:+.5f})"
                    ax.text(j, i, text, ha="center", va="center", color=color, fontsize=9.5, fontweight=bold)
                else:
                    ax.text(j, i, "N/A", ha="center", va="center", color="gray", fontsize=10)

        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    plt.tight_layout()
    out_path = Path("figures/multi_dataset_loss_vs_beta_heatmap.png")
    plt.savefig(out_path, dpi=300)
    print(f"[Saved 2x2 multi-dataset heatmap to {out_path}]")
    plt.close()

def plot_cross_dataset_relative_heatmap():
    # 8 Benchmark settings
    rows = [
        ("ETTh1", 96),
        ("ETTh1", 192),
        ("ETTh2", 96),
        ("ETTh2", 192),
        ("ETTm1", 96),
        ("ETTm1", 192),
        ("ETTm2", 96),
        ("ETTm2", 192),
    ]

    cols = [
        ("Orig DBLoss (β=0.50)", "result/DBLoss"),
        ("Orig DBLoss (β=0.80)", "result/ab/DBLoss_b0.80"),
        ("ArctanDB (β=0.50)", "result/ArctanDBLoss"),
        ("ArctanDB (β=0.80)", "result/ab/ArctanDBLoss_b0.80"),
        ("ArctanDB (β=0.90)", "result/ab/ArctanDBLoss_b0.90"),
    ]

    row_labels = [f"{ds} (H={h})" for ds, h in rows]
    col_labels = [c[0] for c in cols]

    pct_matrix = np.full((len(rows), len(cols)), np.nan)
    raw_mse_matrix = np.full((len(rows), len(cols)), np.nan)
    base_mse_list = []

    for i, (ds, h) in enumerate(rows):
        base_mse, _ = find_metric("result/Arctan", ds, h)
        base_mse_list.append(base_mse)
        for j, (col_name, path) in enumerate(cols):
            # Special case for ETTh2 H=192 BetaSweep
            if ds == "ETTh2" and path == "result/ab/ArctanDBLoss_b0.90" and h == 192:
                m, _ = find_metric("result/ab/BetaSweep/ArctanDBLoss_b0.90_h192", ds, h)
                if m is None:
                    m, _ = find_metric(path, ds, h)
            else:
                m, _ = find_metric(path, ds, h)

            if m is not None:
                raw_mse_matrix[i, j] = m
                pct_matrix[i, j] = ((m - base_mse) / base_mse) * 100.0

    fig, ax = plt.subplots(figsize=(13, 8), dpi=300)
    fig.suptitle("Cross-Dataset Benchmark: % MSE Change vs. Pure Arctan Baseline\n[Green (Negative %) = Beats Pure Arctan | Red (Positive %) = Loses to Pure Arctan]", 
                 fontsize=13, fontweight="bold", y=0.97)

    # Bound color scale between -3.5% and +3.5%
    vbound = 3.5
    im = ax.imshow(pct_matrix, cmap="RdYlGn_r", vmin=-vbound, vmax=vbound, aspect="auto")

    ax.set_xticks(range(len(col_labels)))
    ax.set_xticklabels(col_labels, fontsize=10.5, fontweight="bold", rotation=15, ha="right")
    ax.set_yticks(range(len(row_labels)))
    ax.set_yticklabels([f"{l} (Base: {b:.4f})" for l, b in zip(row_labels, base_mse_list)], fontsize=10.5, fontweight="bold")

    for i in range(len(rows)):
        for j in range(len(cols)):
            pct = pct_matrix[i, j]
            raw = raw_mse_matrix[i, j]
            if not np.isnan(pct):
                bold = "bold" if pct < 0 else "normal"
                color = "white" if abs(pct) > 1.8 else "black"
                text = f"{raw:.5f}\n({pct:+.2f}%)"
                ax.text(j, i, text, ha="center", va="center", color=color, fontsize=9.5, fontweight=bold)
            else:
                ax.text(j, i, "N/A", ha="center", va="center", color="gray", fontsize=9.5)

    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("% Change in Test MSE vs. Pure Arctan Baseline", fontsize=10, fontweight="bold")

    plt.tight_layout()
    out_path = Path("figures/cross_dataset_relative_improvement_heatmap.png")
    plt.savefig(out_path, dpi=300)
    print(f"[Saved cross-dataset summary heatmap to {out_path}]")
    plt.close()

if __name__ == "__main__":
    plot_2x2_dataset_heatmaps()
    plot_cross_dataset_relative_heatmap()

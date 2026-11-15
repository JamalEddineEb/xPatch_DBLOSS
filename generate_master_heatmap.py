#!/usr/bin/env python3
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from pathlib import Path

def main():
    csv_path = Path("figures/master_benchmark_matrix.csv")
    if not csv_path.exists():
        print(f"Error: {csv_path} does not exist.")
        return

    df = pd.read_csv(csv_path)

    # Columns to plot for Core Comparison vs Pure Arctan Baseline
    baseline_col = "tier1_pure_arctan_mse"
    
    methods = [
        ("tier2_dbloss_default_mse", "DBLoss\n(β=0.5)"),
        ("tier2_dbloss_sweep_mse", "DBLoss\n(Tuned β)"),
        ("tier3_arctandb_default_mse", "ArctanDB\n(β=0.5)"),
        ("tier3_arctandb_sweep_mse", "ArctanDB\n(Tuned β)"),
        ("tier4_autodb_mse", "Auto-Beta\nDBLoss"),
        ("tier4_autoadb_mse", "Auto-Beta\nArctanDB"),
    ]

    # Filter out rows where baseline is NaN for relative comparison
    valid_mask = df[baseline_col].notna()
    sub_df = df[valid_mask].copy().reset_index(drop=True)

    settings = sub_df["setting"].tolist()
    baseline_vals = sub_df[baseline_col].values

    # Compute percentage differences: (val - baseline) / baseline * 100
    # Negative = better (lower MSE), Positive = worse
    diff_matrix = []
    raw_matrix = []

    for _, row in sub_df.iterrows():
        base = row[baseline_col]
        row_diffs = []
        row_raw = []
        for col, _ in methods:
            val = row[col]
            if pd.isna(val):
                row_diffs.append(np.nan)
                row_raw.append(np.nan)
            else:
                pct = ((val - base) / base) * 100.0
                row_diffs.append(pct)
                row_raw.append(val)
        diff_matrix.append(row_diffs)
        raw_matrix.append(row_raw)

    diff_matrix = np.array(diff_matrix)
    raw_matrix = np.array(raw_matrix)

    # Colormap centered at 0: Green is negative (% reduction in MSE), Red is positive (% increase in MSE)
    # Clip between -8% and +8% for rich color dynamics
    norm = TwoSlopeNorm(vmin=-6.0, vcenter=0.0, vmax=6.0)
    cmap = plt.cm.RdYlGn_r

    fig, ax = plt.subplots(figsize=(12, 11))
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#f9f9f9")

    im = ax.imshow(diff_matrix, cmap=cmap, norm=norm, aspect="auto")

    # Titles and labels
    ax.set_title("Master Benchmark Matrix: % Δ MSE vs. Pure Arctan Baseline\n(Green = MSE Reduction / Beats Baseline, Red = MSE Degradation)", 
                 fontsize=14, fontweight="bold", pad=20)

    col_labels = [label for _, label in methods]
    ax.set_xticks(range(len(col_labels)))
    ax.set_xticklabels(col_labels, fontsize=11, fontweight="bold")
    ax.set_yticks(range(len(settings)))

    # Enhanced Y labels with baseline MSE
    y_labels = [f"{s}  [Base: {b:.4f}]" for s, b in zip(settings, baseline_vals)]
    ax.set_yticklabels(y_labels, fontsize=10, fontweight="bold")

    # Annotate inside each cell
    for i in range(len(settings)):
        for j in range(len(methods)):
            pct = diff_matrix[i, j]
            raw = raw_matrix[i, j]
            if np.isnan(pct):
                ax.text(j, i, "—", ha="center", va="center", color="#888888", fontsize=11)
            else:
                pct_str = f"{pct:+.2f}%"
                raw_str = f"{raw:.4f}"
                bold = "bold" if pct < 0 else "normal"
                # Text color based on background darkness
                txt_color = "white" if abs(pct) > 3.0 else "black"
                ax.text(j, i, f"{raw_str}\n{pct_str}", ha="center", va="center", 
                        color=txt_color, fontsize=9.5, fontweight=bold)

    # Colorbar
    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.04)
    cbar.set_label("% Δ MSE vs. Baseline (Lower / Green is Better)", fontsize=11, fontweight="bold")
    cbar.ax.tick_params(labelsize=10)

    # Gridlines to separate cells
    ax.set_xticks(np.arange(-0.5, len(methods), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(settings), 1), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=2.5)
    ax.tick_params(which="minor", bottom=False, left=False)

    plt.tight_layout()
    out_path = Path("figures/master_benchmark_heatmap.png")
    plt.savefig(out_path, dpi=250)
    print(f"[Saved Master Benchmark Heatmap to {out_path}]")

def make_full_heatmap(df):
    baseline_col = "tier1_pure_arctan_mse"
    
    all_methods = [
        ("tier2_dbloss_default_mse", "DBLoss\n(β=0.5)"),
        ("tier2_dbloss_sweep_mse", "DBLoss\n(Tuned β)"),
        ("tier3_arctandb_default_mse", "ArctanDB\n(β=0.5)"),
        ("tier3_arctandb_sweep_mse", "ArctanDB\n(Tuned β)"),
        ("tier4_autodb_mse", "Auto-Beta\nDBLoss"),
        ("tier4_autoadb_mse", "Auto-Beta\nArctanDB"),
        ("tier5_bilevel_db_mse", "Bilevel\nDBLoss"),
        ("tier5_bilevel_adb_mse", "Bilevel\nArctanDB"),
        ("tier6_gradnorm_db_mse", "GradNorm\nDBLoss"),
        ("tier6_gradnorm_adb_mse", "GradNorm\nArctanDB"),
    ]

    valid_mask = df[baseline_col].notna()
    sub_df = df[valid_mask].copy().reset_index(drop=True)

    settings = sub_df["setting"].tolist()
    baseline_vals = sub_df[baseline_col].values

    diff_matrix = []
    raw_matrix = []

    for _, row in sub_df.iterrows():
        base = row[baseline_col]
        row_diffs = []
        row_raw = []
        for col, _ in all_methods:
            val = row[col] if col in row else np.nan
            if pd.isna(val):
                row_diffs.append(np.nan)
                row_raw.append(np.nan)
            else:
                pct = ((val - base) / base) * 100.0
                row_diffs.append(pct)
                row_raw.append(val)
        diff_matrix.append(row_diffs)
        raw_matrix.append(row_raw)

    diff_matrix = np.array(diff_matrix)
    raw_matrix = np.array(raw_matrix)

    norm = TwoSlopeNorm(vmin=-6.0, vcenter=0.0, vmax=6.0)
    cmap = plt.cm.RdYlGn_r

    fig, ax = plt.subplots(figsize=(18, 11))
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#f9f9f9")

    im = ax.imshow(diff_matrix, cmap=cmap, norm=norm, aspect="auto")

    ax.set_title("Master Benchmark Full Exploration: % Δ MSE vs. Pure Arctan Baseline\n(Green = MSE Reduction / Beats Baseline, Red = MSE Degradation)", 
                 fontsize=15, fontweight="bold", pad=20)

    col_labels = [label for _, label in all_methods]
    ax.set_xticks(range(len(col_labels)))
    ax.set_xticklabels(col_labels, fontsize=10.5, fontweight="bold")
    ax.set_yticks(range(len(settings)))

    y_labels = [f"{s}  [Base: {b:.4f}]" for s, b in zip(settings, baseline_vals)]
    ax.set_yticklabels(y_labels, fontsize=10, fontweight="bold")

    for i in range(len(settings)):
        for j in range(len(all_methods)):
            pct = diff_matrix[i, j]
            raw = raw_matrix[i, j]
            if np.isnan(pct):
                ax.text(j, i, "—", ha="center", va="center", color="#aaaaaa", fontsize=11)
            else:
                pct_str = f"{pct:+.2f}%"
                raw_str = f"{raw:.4f}"
                bold = "bold" if pct < 0 else "normal"
                txt_color = "white" if abs(pct) > 3.0 else "black"
                ax.text(j, i, f"{raw_str}\n{pct_str}", ha="center", va="center", 
                        color=txt_color, fontsize=8.5, fontweight=bold)

    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.03)
    cbar.set_label("% Δ MSE vs. Baseline (Lower / Green is Better)", fontsize=11, fontweight="bold")
    cbar.ax.tick_params(labelsize=10)

    ax.set_xticks(np.arange(-0.5, len(all_methods), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(settings), 1), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=2.5)
    ax.tick_params(which="minor", bottom=False, left=False)

    plt.tight_layout()
    out_path = Path("figures/master_benchmark_full_heatmap.png")
    plt.savefig(out_path, dpi=250)
    print(f"[Saved Full Benchmark Heatmap to {out_path}]")


if __name__ == "__main__":
    df = pd.read_csv("figures/master_benchmark_matrix.csv")
    main()
    make_full_heatmap(df)

#!/usr/bin/env python3
"""
Publication-Quality Visualization Suite for Hyperparameter Optimization Study.
Evaluates the impact of Decomposition-Based Loss (ArctanDBLoss) vs. Pure Arctan Baseline:
1. Systematic Optimization Progression (Bar Chart across 5 refinement stages).
2. Relative Error Reduction Ranking (Horizontal Bar Chart showing % Delta MSE for candidate configurations).
"""

from pathlib import Path
import re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = PROJECT_ROOT / "figures" / "sensitivity" / "best_combos_comparison.csv"
OUT_DIR = PROJECT_ROOT / "figures" / "sensitivity"

DATASET_META = {
    "ETTh1": {"title": "ETTh1 (Hourly)", "baseline_mse": 0.38110},
    "ETTh2": {"title": "ETTh2 (Hourly)", "baseline_mse": 0.28677},
    "ETTm2": {"title": "ETTm2 (15-min)", "baseline_mse": 0.17288},
}


def clean_configuration_label(raw_setting: str, is_best: bool, alpha: float, beta: float) -> str:
    """Format raw setting string into a clean, professional scientific label."""
    if "Pure Arctan" in raw_setting:
        return "Pure Arctan (Baseline)"
    if "Canonical" in raw_setting:
        return "Canonical ArctanDB (α=0.08, β=0.50)"
    if "1D Best Alpha" in raw_setting:
        return f"1D Optimal α (α={alpha:.2f}, β=0.50)"
    if "1D Best Beta" in raw_setting:
        return f"1D Optimal β (α=0.08, β={beta:.2f})"
    
    if is_best:
        return f"Joint Optimum (α={alpha:.2f}, β={beta:.2f}) ★"
    return f"Config (α={alpha:.2f}, β={beta:.2f})"


def plot_progression_barchart(df: pd.DataFrame):
    """
    Plots the 5-stage systematic optimization progression:
    Pure Arctan -> Canonical ArctanDB -> 1D Optimal Alpha -> 1D Optimal Beta -> Joint Optimum.
    """
    datasets = ["ETTh1", "ETTh2", "ETTm2"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.4), dpi=300)
    fig.patch.set_facecolor("#ffffff")

    stage_colors = ["#757575", "#90A4AE", "#4DB6AC", "#00897B", "#1565C0"]
    stage_names = [
        "Pure Arctan\n(Baseline)",
        "Canonical DB\n(α=0.08, β=0.50)",
        "1D Optimal α\n(Fixed β=0.50)",
        "1D Optimal β\n(Fixed α=0.08)",
        "Joint Optimum\n(Tuned α*, β*)",
    ]

    for idx, ds in enumerate(datasets):
        ax = axes[idx]
        ax.set_facecolor("#FAFAFA")
        sub = df[df["dataset"] == ds].copy()

        # Locate rows for the 5 key stages
        row_base = sub[sub["setting"].str.contains("Pure Arctan")].iloc[0]
        row_canon = sub[sub["setting"].str.contains("Canonical")].iloc[0]
        row_alpha = sub[sub["setting"].str.contains("1D Best Alpha")].iloc[0]
        row_beta = sub[sub["setting"].str.contains("1D Best Beta")].iloc[0]
        row_joint = sub[sub["is_best"]].iloc[0]

        stage_rows = [row_base, row_canon, row_alpha, row_beta, row_joint]
        mses = [r["mse"] for r in stage_rows]
        deltas = [r["pct_delta_vs_arctan"] for r in stage_rows]
        base_mse = mses[0]

        # Draw bars
        bars = ax.bar(
            range(5),
            mses,
            color=stage_colors,
            width=0.62,
            edgecolor="#222222",
            linewidth=1.0,
            zorder=3,
        )

        # Baseline horizontal reference line
        ax.axhline(base_mse, color="#D32F2F", linestyle="--", linewidth=1.3, alpha=0.85, zorder=2)

        # Dynamic y-axis scaling
        min_val = min(mses)
        max_val = max(mses)
        span = max_val - min_val
        y_min = min_val - 0.7 * span
        y_max = max_val + 0.45 * span
        ax.set_ylim(y_min, y_max)

        # Annotations on bars
        for bar_idx, bar in enumerate(bars):
            val = mses[bar_idx]
            d = deltas[bar_idx]
            is_joint = (bar_idx == 4)

            # Format label
            if bar_idx == 0:
                txt = f"{val:.4f}\n(Baseline)"
                color = "#424242"
                weight = "semibold"
            elif d < 0:
                txt = f"{val:.4f}\n({d:+.2f}%)"
                color = "#0D47A1" if is_joint else "#00695C"
                weight = "bold" if is_joint else "semibold"
            else:
                txt = f"{val:.4f}\n({d:+.2f}%)"
                color = "#C62828"
                weight = "normal"

            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + 0.02 * (y_max - y_min),
                txt,
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight=weight,
                color=color,
                zorder=4,
            )

        title_info = DATASET_META.get(ds, {"title": ds})
        ax.set_title(title_info["title"], fontsize=12, fontweight="bold", pad=12, color="#212121")
        ax.set_xticks(range(5))
        ax.set_xticklabels(stage_names, fontsize=8.2, fontweight="medium")
        if idx == 0:
            ax.set_ylabel("Normalized Test MSE (Lower is Better)", fontsize=10.5, fontweight="bold")
        ax.grid(axis="y", linestyle=":", alpha=0.6, zorder=1)

    fig.suptitle(
        "Optimization Progression of Decomposition Loss (ArctanDBLoss) Across Benchmark Datasets",
        fontsize=13.5,
        fontweight="bold",
        color="#111111",
        y=1.02,
    )
    plt.tight_layout()

    for fname in ["hyperparameter_optimization_progression", "best_combos_progression_barchart"]:
        for fmt in ["png", "pdf"]:
            out_file = OUT_DIR / f"{fname}.{fmt}"
            plt.savefig(out_file, bbox_inches="tight", dpi=300)

    print(f"[Plotting] Saved progression figure: {OUT_DIR / 'hyperparameter_optimization_progression.png'}")
    plt.close()


def plot_relative_error_reduction(df: pd.DataFrame):
    """
    Plots a clean, uncluttered horizontal ranking of percentage MSE reduction vs. Pure Arctan Baseline.
    Negative values indicate error reduction (superior model performance).
    """
    datasets = ["ETTh1", "ETTh2", "ETTm2"]
    fig, axes = plt.subplots(1, 3, figsize=(17, 6.2), dpi=300)
    fig.patch.set_facecolor("#ffffff")

    for idx, ds in enumerate(datasets):
        ax = axes[idx]
        ax.set_facecolor("#FAFAFA")
        sub = df[df["dataset"] == ds].copy()

        # Exclude pure baseline row for delta ranking
        sub_configs = sub[~sub["setting"].str.contains("Pure Arctan")].copy()
        sub_configs = sub_configs.sort_values("pct_delta_vs_arctan", ascending=True).reset_index(drop=True)

        n_items = len(sub_configs)
        y_positions = np.arange(n_items)
        deltas = sub_configs["pct_delta_vs_arctan"].values
        is_best_flags = sub_configs["is_best"].values

        # Build clean professional labels
        labels = []
        for _, row in sub_configs.iterrows():
            lbl = clean_configuration_label(row["setting"], row["is_best"], row["alpha"], row["beta"])
            labels.append(lbl)

        # Bar colors: Best=Deep Blue, Other Improvements=Forest Green, Degradations=Muted Red
        colors = []
        edge_colors = []
        line_widths = []
        for d, b in zip(deltas, is_best_flags):
            if b:
                colors.append("#1565C0")      # Vibrant Academic Blue
                edge_colors.append("#0D47A1")
                line_widths.append(1.5)
            elif d < 0:
                colors.append("#2E7D32")      # Forest Green
                edge_colors.append("#1B5E20")
                line_widths.append(0.8)
            else:
                colors.append("#C62828")      # Muted Red
                edge_colors.append("#8E0000")
                line_widths.append(0.8)

        bars = ax.barh(
            y_positions,
            deltas,
            color=colors,
            edgecolor=edge_colors,
            linewidth=line_widths,
            height=0.62,
            zorder=3,
        )

        # Baseline zero reference line
        ax.axvline(0, color="#212121", linestyle="-", linewidth=1.2, zorder=2)

        # X-axis limits with generous margin
        min_d = min(deltas)
        max_d = max(deltas)
        x_min = min(min_d * 1.35, -0.6)
        x_max = max(max_d * 1.5, 0.4)
        ax.set_xlim(x_min, x_max)

        # Numerical labels with clean offset
        for bar_idx, (bar, d, b) in enumerate(zip(bars, deltas, is_best_flags)):
            offset = (x_max - x_min) * 0.02
            if d < 0:
                x_pos = d - offset
                ha = "right"
            else:
                x_pos = d + offset
                ha = "left"

            txt_weight = "bold" if b else "medium"
            txt_color = "#0D47A1" if b else ("#1B5E20" if d < 0 else "#8E0000")

            ax.text(
                x_pos,
                bar.get_y() + bar.get_height() / 2.0,
                f"{d:+.2f}%",
                ha=ha,
                va="center",
                fontsize=8.5,
                fontweight=txt_weight,
                color=txt_color,
                zorder=4,
            )

        title_info = DATASET_META.get(ds, {"title": ds, "baseline_mse": 0.0})
        ax.set_title(
            f"{title_info['title']}\n(Baseline MSE: {title_info['baseline_mse']:.4f})",
            fontsize=11.5,
            fontweight="bold",
            pad=10,
            color="#212121",
        )
        ax.set_yticks(y_positions)
        ax.set_yticklabels(labels, fontsize=8.5, fontweight="medium")
        ax.invert_yaxis()  # Best on top
        ax.set_xlabel(
            "% Δ Test MSE vs. Pure Arctan Baseline\n(Negative Values = Error Reduction / Superior)",
            fontsize=9.5,
            fontweight="bold",
        )
        ax.grid(axis="x", linestyle=":", alpha=0.6, zorder=1)

    # Custom legend
    legend_patches = [
        mpatches.Patch(facecolor="#1565C0", edgecolor="#0D47A1", label="Optimal Joint Configuration (★)"),
        mpatches.Patch(facecolor="#2E7D32", edgecolor="#1B5E20", label="Candidate Configuration (Error Reduction)"),
        mpatches.Patch(facecolor="#C62828", edgecolor="#8E0000", label="Candidate Configuration (Degradation)"),
    ]
    fig.legend(
        handles=legend_patches,
        loc="lower center",
        ncol=3,
        fontsize=9.5,
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#CCCCCC",
        bbox_to_anchor=(0.5, -0.04),
    )

    fig.suptitle(
        "Empirical Error Reduction Across Decomposition Loss Configurations (% Δ Test MSE vs. Pure Arctan)",
        fontsize=13.5,
        fontweight="bold",
        color="#111111",
        y=1.02,
    )
    plt.tight_layout()

    for fname in ["configuration_relative_error_reduction", "best_combos_delta_ranking"]:
        for fmt in ["png", "pdf"]:
            out_file = OUT_DIR / f"{fname}.{fmt}"
            plt.savefig(out_file, bbox_inches="tight", dpi=300)

    print(f"[Plotting] Saved delta ranking figure: {OUT_DIR / 'configuration_relative_error_reduction.png'}")
    plt.close()


def main():
    if not CSV_PATH.exists():
        print(f"Error: {CSV_PATH} not found.")
        return
    df = pd.read_csv(CSV_PATH)
    plot_progression_barchart(df)
    plot_relative_error_reduction(df)
    print("[Done] All hyperparameter optimization figures updated with clean academic design!")


if __name__ == "__main__":
    main()

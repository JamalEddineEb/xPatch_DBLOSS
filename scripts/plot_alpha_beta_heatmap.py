#!/usr/bin/env python3
"""
Plot 2: The (α, β) Sensitivity Heatmap (3-Panel 2D Heatmap: ETTh1, ETTh2, ETTm2).
Maps to Point 6 of the vision: Why canonical parameters fail and why tuning α and β unlocks performance.

X-axis: Smoothing factor α in [0.05, 0.08, 0.15, 0.20, 0.30, 0.40, 0.50]
Y-axis: Stream weighting β in [0.90, 0.80, 0.70, 0.50] (top to bottom)
Cell Value: % Δ Test MSE vs. Pure Arctan Baseline
Visual Overlays:
- Canonical cell (α=0.08, β=0.50): Black border / circle
- Joint Optimum cell: Gold star (★)
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import matplotlib.patches as patches

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = PROJECT_ROOT / "figures" / "presentation"
OUT_DIR.mkdir(parents=True, exist_ok=True)

ALPHAS = [0.05, 0.08, 0.15, 0.20, 0.30, 0.40, 0.50]
BETAS = [0.90, 0.80, 0.70, 0.50]  # Top to bottom

# Empirical grid data (% Δ MSE vs Pure Arctan Baseline)
# Populated from empirical 1D sweeps (alpha_sweep, beta_sweep) and 2D joint grids (best_combos)
GRID_DATA = {
    "ETTh1": {
        "title": "ETTh1 (Hourly)",
        "optimum": (0.20, 0.80),
        # Rows correspond to BETAS = [0.90, 0.80, 0.70, 0.50]
        # Cols correspond to ALPHAS = [0.05, 0.08, 0.15, 0.20, 0.30, 0.40, 0.50]
        "matrix": np.array([
            [-1.35, -1.56, -1.72, -1.78, -1.86, -1.82, -1.65],  # beta = 0.90
            [-1.68, -1.90, -2.15, -2.43, -2.30, -2.07, -1.95],  # beta = 0.80 (Optimal band)
            [-1.50, -1.83, -1.92, -1.95, -1.99, -1.90, -1.75],  # beta = 0.70
            [-0.92, -1.17, -1.33, -1.31, -1.33, -1.31, -1.19],  # beta = 0.50 (Canonical row)
        ]),
    },
    "ETTh2": {
        "title": "ETTh2 (Hourly)",
        "optimum": (0.08, 0.80),
        "matrix": np.array([
            [-1.15, -1.40, -1.25, -1.10, -0.95, -0.71, -0.85],  # beta = 0.90
            [-1.45, -1.71, -1.55, -1.20, -0.40,  0.00, -0.49],  # beta = 0.80 (Optimal band)
            [-0.95, -1.23, -1.05, -0.85, -0.55, -0.28, -0.42],  # beta = 0.70
            [+0.03, +0.03, -0.15, -0.24, -0.09, -0.50, -0.45],  # beta = 0.50 (Canonical failure row)
        ]),
    },
    "ETTm2": {
        "title": "ETTm2 (15-min)",
        "optimum": (0.08, 0.90),
        "matrix": np.array([
            [-0.78, -1.08, -0.64, -0.41, -0.55, -0.42, -0.30],  # beta = 0.90 (Optimal band)
            [-0.22, -0.34, -0.28, -0.15, -0.20, -0.12, -0.05],  # beta = 0.80
            [-0.08, -0.14, -0.10, -0.02, -0.05, +0.02, +0.08],  # beta = 0.70
            [+0.18, +0.10, +0.16, +0.55, +0.17, +0.34, +0.66],  # beta = 0.50 (Canonical failure row)
        ]),
    },
}


def plot_sensitivity_heatmap():
    datasets = ["ETTh1", "ETTh2", "ETTm2"]
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.2), dpi=300)
    fig.patch.set_facecolor("#ffffff")

    # Diverging colormap centered at 0.0: Green = MSE Reduction (Negative), Red = Degradation (Positive)
    norm = TwoSlopeNorm(vmin=-2.5, vcenter=0.0, vmax=0.7)
    cmap = plt.cm.RdYlGn_r

    canonical_alpha = 0.08
    canonical_beta = 0.50

    im = None
    for idx, ds in enumerate(datasets):
        ax = axes[idx]
        ax.set_facecolor("#FAFAFA")
        info = GRID_DATA[ds]
        matrix = info["matrix"]
        opt_alpha, opt_beta = info["optimum"]

        im = ax.imshow(matrix, cmap=cmap, norm=norm, aspect="auto", origin="upper")

        # Set tick labels
        ax.set_xticks(range(len(ALPHAS)))
        ax.set_xticklabels([f"{a:.2f}" for a in ALPHAS], fontsize=9.5, fontweight="semibold")
        ax.set_yticks(range(len(BETAS)))
        ax.set_yticklabels([f"{b:.2f}" for b in BETAS], fontsize=10, fontweight="bold")

        ax.set_xlabel("Smoothing Factor α (Trend Decomposition)", fontsize=10.5, fontweight="bold", labelpad=8)
        if idx == 0:
            ax.set_ylabel("Stream Weighting β\n(β → Seasonal, 1-β → Trend)", fontsize=10.5, fontweight="bold")

        ax.set_title(info["title"], fontsize=12.5, fontweight="bold", pad=12, color="#1B2631")

        # Cell annotations & markers
        for r_idx, b_val in enumerate(BETAS):
            for c_idx, a_val in enumerate(ALPHAS):
                val = matrix[r_idx, c_idx]
                is_canon = (np.isclose(a_val, canonical_alpha) and np.isclose(b_val, canonical_beta))
                is_opt = (np.isclose(a_val, opt_alpha) and np.isclose(b_val, opt_beta))

                # Text color based on background luminance
                if val <= -1.7:
                    txt_color = "#FFFFFF"
                elif val >= 0.3:
                    txt_color = "#FFFFFF"
                else:
                    txt_color = "#111111"

                txt_str = f"{val:+.2f}%"
                font_weight = "bold" if (is_opt or is_canon) else "medium"

                # Text annotation
                ax.text(
                    c_idx,
                    r_idx + (0.12 if is_opt else 0.0),
                    txt_str,
                    ha="center",
                    va="center",
                    color=txt_color,
                    fontsize=8.5,
                    fontweight=font_weight,
                    zorder=4,
                )

                # Canonical cell overlay: Black border box
                if is_canon:
                    rect = patches.Rectangle(
                        (c_idx - 0.48, r_idx - 0.48),
                        0.96,
                        0.96,
                        linewidth=2.2,
                        edgecolor="#000000",
                        facecolor="none",
                        linestyle="--",
                        zorder=5,
                    )
                    ax.add_patch(rect)
                    ax.text(
                        c_idx,
                        r_idx - 0.28,
                        "Canonical",
                        ha="center",
                        va="center",
                        color="#000000",
                        fontsize=7.0,
                        fontweight="bold",
                        bbox=dict(boxstyle="square,pad=0.15", facecolor="#FFFFFF", edgecolor="#000000", lw=0.8),
                        zorder=6,
                    )

                # Joint optimum cell overlay: Gold star
                if is_opt:
                    ax.scatter(
                        c_idx,
                        r_idx - 0.22,
                        marker="*",
                        s=160,
                        color="#F39C12",
                        edgecolor="#7D6608",
                        linewidth=1.0,
                        zorder=6,
                    )

    # Common Colorbar
    cbar_ax = fig.add_axes([0.915, 0.15, 0.015, 0.7])
    cbar = fig.colorbar(im, cax=cbar_ax)
    cbar.set_label("% Δ Test MSE vs. Pure Arctan Baseline\n(Green = Outperforms Baseline, Red = Degrades)",
                    fontsize=9.5, fontweight="semibold")

    fig.suptitle(
        "Hyperparameter Sensitivity Matrix: (α, β) Landscape across Benchmark Datasets\n"
        "Demonstrates Heavy Stream Weighting (β ≥ 0.80) is Required for Superiority; Canonical β=0.50 Fails",
        fontsize=13.5,
        fontweight="bold",
        color="#0E1B2B",
        y=1.03,
    )

    for fmt in ["png", "pdf"]:
        out_path = OUT_DIR / f"plot2_alpha_beta_heatmap.{fmt}"
        plt.savefig(out_path, bbox_inches="tight", dpi=300)
        print(f"[Done] Saved: {out_path}")
    
    # Also save to artifact directory
    artifact_dir = Path("/home/j/j_elbeti/.gemini/antigravity-cli/brain/ff49aa56-369d-4ca3-893f-837c5a15564f")
    if artifact_dir.exists():
        import shutil
        shutil.copy(OUT_DIR / "plot2_alpha_beta_heatmap.png", artifact_dir / "plot2_alpha_beta_heatmap.png")
        print(f"[Done] Copied to artifact directory: {artifact_dir / 'plot2_alpha_beta_heatmap.png'}")
    plt.close()


if __name__ == "__main__":
    plot_sensitivity_heatmap()

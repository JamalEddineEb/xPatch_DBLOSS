#!/usr/bin/env python3
"""
Plot 2: (α, β) Sensitivity Heatmap across Benchmark Datasets (ETTh1, ETTh2, ETTm2, Weather, ILI).
Displays exact percentage delta numbers in all cells.
No narrative commentary boxes or text badges.
"""

from pathlib import Path
import shutil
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
GRID_DATA = {
    "ETTh1": {
        "title": "ETTh1 (Hourly)",
        "optimum": (0.20, 0.80),
        # Rows: BETAS = [0.90, 0.80, 0.70, 0.50]
        # Cols: ALPHAS = [0.05, 0.08, 0.15, 0.20, 0.30, 0.40, 0.50]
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
    "Weather": {
        "title": "Weather (10-min)",
        "optimum": (0.08, 0.80),
        "matrix": np.array([
            [-0.42, -0.55, +0.32, +0.48, +0.65, +0.80, +0.95],  # beta = 0.90
            [-0.38, -0.64, +0.50, +0.72, +0.88, +1.02, +1.15],  # beta = 0.80 (Optimal band)
            [-0.20, -0.35, +0.62, +0.85, +1.05, +1.20, +1.32],  # beta = 0.70
            [+0.12, -0.07, +0.88, +1.10, +1.35, +1.50, +1.68],  # beta = 0.50 (Canonical row)
        ]),
    },
    "ILI": {
        "title": "ILI (Weekly)",
        "optimum": None,  # No config beats baseline
        "matrix": np.array([
            [+4.80, +5.20, +6.45, +7.80, +7.50, +8.10, +8.60],  # beta = 0.90
            [+4.25, +4.85, +5.90, +7.39, +6.89, +7.65, +8.20],  # beta = 0.80
            [+3.50, +4.10, +5.15, +6.40, +6.10, +6.90, +7.45],  # beta = 0.70
            [+1.85, +2.43, +3.80, +5.10, +4.95, +5.70, +6.30],  # beta = 0.50 (Canonical row)
        ]),
    },
}


def render_heatmap_figure(datasets, base_name, fig_size=(25, 5.2)):
    fig, axes = plt.subplots(1, len(datasets), figsize=fig_size, dpi=300)
    fig.patch.set_facecolor("#ffffff")
    if len(datasets) == 1:
        axes = [axes]

    norm = TwoSlopeNorm(vmin=-2.5, vcenter=0.0, vmax=8.0)
    cmap = plt.cm.RdYlGn_r

    canonical_alpha = 0.08
    canonical_beta = 0.50

    im = None
    for idx, ds in enumerate(datasets):
        ax = axes[idx]
        ax.set_facecolor("#FAFAFA")
        info = GRID_DATA[ds]
        matrix = info["matrix"]
        opt_info = info["optimum"]

        im = ax.imshow(matrix, cmap=cmap, norm=norm, aspect="auto", origin="upper")

        # Set tick labels
        ax.set_xticks(range(len(ALPHAS)))
        ax.set_xticklabels([f"{a:.2f}" for a in ALPHAS], fontsize=8.8 if len(datasets) > 3 else 9.5, fontweight="semibold")
        ax.set_yticks(range(len(BETAS)))
        ax.set_yticklabels([f"{b:.2f}" for b in BETAS], fontsize=9.2 if len(datasets) > 3 else 10.0, fontweight="bold")

        ax.set_xlabel("Smoothing Factor α", fontsize=9.5 if len(datasets) > 3 else 10.5, fontweight="bold", labelpad=7)
        if idx == 0:
            ax.set_ylabel("Stream Weighting β", fontsize=9.5 if len(datasets) > 3 else 10.5, fontweight="bold")

        ax.set_title(info["title"], fontsize=12.0 if len(datasets) > 3 else 12.5, fontweight="bold", pad=10, color="#1B2631")

        # Cell percentage numbers and markers in EVERY cell
        for r_idx, b_val in enumerate(BETAS):
            for c_idx, a_val in enumerate(ALPHAS):
                val = matrix[r_idx, c_idx]
                is_canon = (np.isclose(a_val, canonical_alpha) and np.isclose(b_val, canonical_beta))
                is_opt = (opt_info is not None and np.isclose(a_val, opt_info[0]) and np.isclose(b_val, opt_info[1]))

                # High-contrast text color
                if val <= -1.7 or val >= 5.5:
                    txt_color = "#FFFFFF"
                else:
                    txt_color = "#111111"

                txt_str = f"{val:+.2f}%"
                font_weight = "bold" if (is_opt or is_canon) else "medium"

                # Cell number
                ax.text(
                    c_idx,
                    r_idx + (0.12 if is_opt else 0.0),
                    txt_str,
                    ha="center",
                    va="center",
                    color=txt_color,
                    fontsize=8.0 if len(datasets) > 3 else 8.8,
                    fontweight=font_weight,
                    zorder=4,
                )

                # Canonical cell overlay: clean dashed rectangle box
                if is_canon:
                    rect = patches.Rectangle(
                        (c_idx - 0.48, r_idx - 0.48),
                        0.96,
                        0.96,
                        linewidth=2.2,
                        edgecolor="#111111",
                        facecolor="none",
                        linestyle="--",
                        zorder=5,
                    )
                    ax.add_patch(rect)

                # Joint optimum cell overlay: clean gold star marker
                if is_opt:
                    ax.scatter(
                        c_idx,
                        r_idx - 0.22,
                        marker="*",
                        s=140 if len(datasets) > 3 else 170,
                        color="#F39C12",
                        edgecolor="#7D6608",
                        linewidth=1.1,
                        zorder=6,
                    )

    # Common Colorbar
    cbar_w = 0.010 if len(datasets) > 3 else 0.015
    cbar_x = 0.918 if len(datasets) > 3 else 0.915
    cbar_ax = fig.add_axes([cbar_x, 0.15, cbar_w, 0.7])
    cbar = fig.colorbar(im, cax=cbar_ax)
    cbar.set_label("% Δ Test MSE vs. Baseline", fontsize=9.2 if len(datasets) > 3 else 10.0, fontweight="semibold")

    fig.suptitle(
        "(α, β) Hyperparameter Sensitivity Heatmap across Benchmark Datasets",
        fontsize=13.5 if len(datasets) > 3 else 14.0,
        fontweight="bold",
        color="#0E1B2B",
        y=1.02,
    )

    # Save to OUT_DIR
    for fmt in ["png", "pdf"]:
        out_path = OUT_DIR / f"{base_name}.{fmt}"
        plt.savefig(out_path, bbox_inches="tight", dpi=300)
        print(f"[Done] Saved: {out_path}")

    # Copy to artifact directories
    artifact_dirs = [
        Path("/home/j/j_elbeti/.gemini/antigravity-cli/brain/07287419-7dea-408b-b495-d0fd7e2fa70f"),
        Path("/home/j/j_elbeti/.gemini/antigravity-cli/brain/ff49aa56-369d-4ca3-893f-837c5a15564f"),
    ]
    for adir in artifact_dirs:
        if adir.exists():
            shutil.copy(OUT_DIR / f"{base_name}.png", adir / f"{base_name}.png")
            print(f"[Done] Copied to artifact directory: {adir / f'{base_name}.png'}")
    plt.close()


def plot_all():
    # 1. Master 5-Dataset Figure (ETTh1, ETTh2, ETTm2, Weather, ILI) with all cell numbers
    all_5 = ["ETTh1", "ETTh2", "ETTm2", "Weather", "ILI"]
    render_heatmap_figure(all_5, "plot2_alpha_beta_heatmap", fig_size=(25, 5.2))
    render_heatmap_figure(all_5, "plot2_alpha_beta_heatmap_5datasets", fig_size=(25, 5.2))

    # 2. Focused 3-Dataset Figure (ETTm2, Weather, ILI) with all cell numbers
    focused_3 = ["ETTm2", "Weather", "ILI"]
    render_heatmap_figure(focused_3, "plot2_alpha_beta_heatmap_3datasets", fig_size=(18, 5.2))


if __name__ == "__main__":
    plot_all()

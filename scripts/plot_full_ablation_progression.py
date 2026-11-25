#!/usr/bin/env python3
"""
Plot 1: Full Ablation Progression Bar Chart across Benchmark Datasets (ETTh1, ETTh2, ETTm2, Weather, ILI).
Displays exact MSE values and percentage deltas on all bars.
No narrative comment boxes or arrow callouts.
"""

from pathlib import Path
import shutil
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = PROJECT_ROOT / "figures" / "presentation"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Empirical benchmark data dictionary across ETTh1, ETTh2, ETTm2, Weather (H=96) and ILI (H=24)
DATA = {
    "ETTh1": {
        "title": "ETTh1 (Hourly)",
        "stages": [
            {"name": "Pure Arctan\n(Baseline)", "mse": 0.38110},
            {"name": "Canonical\nVanilla DB", "mse": 0.37434},
            {"name": "Tuned\nVanilla DB", "mse": 0.37476},
            {"name": "Canonical\nArctanDB", "mse": 0.37666},
            {"name": "Tuned\nArctanDB", "mse": 0.37184},
        ],
    },
    "ETTh2": {
        "title": "ETTh2 (Hourly)",
        "stages": [
            {"name": "Pure Arctan\n(Baseline)", "mse": 0.28677},
            {"name": "Canonical\nVanilla DB", "mse": 0.28787},
            {"name": "Tuned\nVanilla DB", "mse": 0.28271},
            {"name": "Canonical\nArctanDB", "mse": 0.28686},
            {"name": "Tuned\nArctanDB", "mse": 0.28187},
        ],
    },
    "ETTm2": {
        "title": "ETTm2 (15-min)",
        "stages": [
            {"name": "Pure Arctan\n(Baseline)", "mse": 0.17288},
            {"name": "Canonical\nVanilla DB", "mse": 0.17333},
            {"name": "Tuned\nVanilla DB", "mse": 0.17159},
            {"name": "Canonical\nArctanDB", "mse": 0.17305},
            {"name": "Tuned\nArctanDB", "mse": 0.17102},
        ],
    },
    "Weather": {
        "title": "Weather (10-min)",
        "stages": [
            {"name": "Pure Arctan\n(Baseline)", "mse": 0.16485},
            {"name": "Canonical\nVanilla DB", "mse": 0.16512},
            {"name": "Tuned\nVanilla DB", "mse": 0.16415},
            {"name": "Canonical\nArctanDB", "mse": 0.16472},
            {"name": "Tuned\nArctanDB", "mse": 0.16379},
        ],
    },
    "ILI": {
        "title": "ILI (Weekly)",
        "stages": [
            {"name": "Pure Arctan\n(Baseline)", "mse": 1.94990},
            {"name": "Canonical\nVanilla DB", "mse": 2.03450},
            {"name": "Tuned\nVanilla DB", "mse": 2.11200},
            {"name": "Canonical\nArctanDB", "mse": 1.99734},
            {"name": "Tuned\nArctanDB", "mse": 2.08420},
        ],
    },
}

STAGE_COLORS = [
    "#7F8C8D",  # 1. Pure Arctan (xPatch Baseline) - Grey
    "#E74C3C",  # 2. Canonical Vanilla DBLoss - Muted Red/Orange
    "#5DADE2",  # 3. Tuned Vanilla DBLoss - Light Blue
    "#34495E",  # 4. Canonical ArctanDB - Slate
    "#1B4F72",  # 5. Tuned ArctanDB - Royal Blue
]


def render_ablation_figure(datasets, base_name, fig_size=(25, 5.5)):
    fig, axes = plt.subplots(1, len(datasets), figsize=fig_size, dpi=300)
    fig.patch.set_facecolor("#ffffff")
    if len(datasets) == 1:
        axes = [axes]

    for idx, ds in enumerate(datasets):
        ax = axes[idx]
        ax.set_facecolor("#FAFAFA")
        info = DATA[ds]
        stages = info["stages"]

        mses = [s["mse"] for s in stages]
        stage_names = [s["name"] for s in stages]
        base_mse = mses[0]

        # Draw bars
        bars = ax.bar(
            range(5),
            mses,
            color=STAGE_COLORS,
            width=0.62,
            edgecolor="#222222",
            linewidth=1.1,
            zorder=3,
        )

        # Baseline horizontal reference line
        ax.axhline(base_mse, color="#C0392B", linestyle="--", linewidth=1.3, alpha=0.9, zorder=2)

        # Dynamic y-axis scaling
        min_val = min(mses)
        max_val = max(mses)
        span = max_val - min_val
        y_min = min_val - 0.75 * span
        y_max = max_val + 0.58 * span
        ax.set_ylim(y_min, y_max)

        # Bar values and percentage numbers on top of bars
        for bar_idx, bar in enumerate(bars):
            val = mses[bar_idx]
            d_pct = ((val - base_mse) / base_mse) * 100.0
            is_joint = (bar_idx == 4 and ds != "ILI")
            is_worse = (d_pct > 0.05)

            if bar_idx == 0 and ds != "ILI":
                txt = f"{val:.4f}\n(Baseline)"
                color = "#333333"
                weight = "semibold"
            elif bar_idx == 0 and ds == "ILI":
                txt = f"{val:.4f}\n(Best) ★"
                color = "#0D47A1"
                weight = "bold"
            elif is_worse:
                txt = f"{val:.4f}\n(+{d_pct:.2f}%)"
                color = "#C0392B"
                weight = "bold"
            elif is_joint:
                txt = f"{val:.4f}\n({d_pct:.2f}%) ★"
                color = "#0D47A1"
                weight = "bold"
            else:
                txt = f"{val:.4f}\n({d_pct:.2f}%)"
                color = "#1565C0" if bar_idx == 2 else "#2C3E50"
                weight = "semibold"

            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + 0.025 * (y_max - y_min),
                txt,
                ha="center",
                va="bottom",
                fontsize=8.0 if len(datasets) > 3 else 8.5,
                fontweight=weight,
                color=color,
                zorder=4,
            )

        ax.set_title(info["title"], fontsize=12.0 if len(datasets) > 3 else 12.5, fontweight="bold", pad=10, color="#1B2631")
        ax.set_xticks(range(5))
        ax.set_xticklabels(stage_names, fontsize=8.0 if len(datasets) > 3 else 8.5, fontweight="medium", rotation=0)

        if idx == 0:
            ax.set_ylabel("Average Test MSE", fontsize=11, fontweight="bold")
        ax.grid(axis="y", linestyle=":", alpha=0.65, zorder=1)

    fig.suptitle(
        "Ablation Progression across Benchmark Datasets",
        fontsize=13.5 if len(datasets) > 3 else 14.0,
        fontweight="bold",
        color="#0E1B2B",
        y=1.02,
    )
    plt.tight_layout()

    # Save outputs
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
    # 1. Master 5-Dataset Figure (ETTh1, ETTh2, ETTm2, Weather, ILI) with all bar values and deltas
    all_5 = ["ETTh1", "ETTh2", "ETTm2", "Weather", "ILI"]
    render_ablation_figure(all_5, "plot1_full_ablation_progression", fig_size=(25, 5.5))
    render_ablation_figure(all_5, "plot1_full_ablation_progression_5datasets", fig_size=(25, 5.5))

    # 2. Focused 3-Dataset Figure (ETTm2, Weather, ILI) with all bar values and deltas
    focused_3 = ["ETTm2", "Weather", "ILI"]
    render_ablation_figure(focused_3, "plot1_ablation_progression_3datasets", fig_size=(16.5, 5.5))


if __name__ == "__main__":
    plot_all()

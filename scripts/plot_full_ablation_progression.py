#!/usr/bin/env python3
"""
Plot 1: Full Ablation Progression Bar Chart (5 Stages across ETTh1, ETTh2, ETTm2).
Maps to Points 4, 5, 6, and 7 of the project vision.

Compares 5 distinct stages:
1. Pure Arctan (xPatch Baseline) (Grey)
2. Canonical Vanilla DBLoss (MSE/MAE, α=0.08, β=0.50) (Muted Red/Orange)
3. Tuned Vanilla DBLoss (α*, β*) (Light Blue)
4. Canonical ArctanDB (α=0.08, β=0.50) (Slate)
5. Tuned ArctanDB (Joint Optimum α*, β*) (Royal Blue)
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = PROJECT_ROOT / "figures" / "presentation"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Data dictionary matching empirical benchmark outputs across ETTh1, ETTh2, ETTm2 (H=96)
DATA = {
    "ETTh1": {
        "title": "ETTh1 (Hourly)",
        "stages": [
            {"name": "Pure Arctan\n(Baseline)", "mse": 0.38110, "label": "Baseline"},
            {"name": "Canonical Vanilla DB\n(α=0.08, β=0.50)", "mse": 0.37434, "label": "-1.77%"},
            {"name": "Tuned Vanilla DB\n(β=0.80)", "mse": 0.37476, "label": "-1.66%"},
            {"name": "Canonical ArctanDB\n(α=0.08, β=0.50)", "mse": 0.37666, "label": "-1.17%"},
            {"name": "Tuned ArctanDB\n(α=0.20, β=0.80) ★", "mse": 0.37184, "label": "-2.43%"},
        ],
    },
    "ETTh2": {
        "title": "ETTh2 (Hourly)",
        "stages": [
            {"name": "Pure Arctan\n(Baseline)", "mse": 0.28677, "label": "Baseline"},
            {"name": "Canonical Vanilla DB\n(α=0.08, β=0.50)", "mse": 0.28787, "label": "+0.38%"},  # Out-of-the-box failure
            {"name": "Tuned Vanilla DB\n(β=0.80)", "mse": 0.28271, "label": "-1.42%"},
            {"name": "Canonical ArctanDB\n(α=0.08, β=0.50)", "mse": 0.28686, "label": "+0.03%"},
            {"name": "Tuned ArctanDB\n(α=0.08, β=0.80) ★", "mse": 0.28187, "label": "-1.71%"},
        ],
    },
    "ETTm2": {
        "title": "ETTm2 (15-min)",
        "stages": [
            {"name": "Pure Arctan\n(Baseline)", "mse": 0.17288, "label": "Baseline"},
            {"name": "Canonical Vanilla DB\n(α=0.08, β=0.50)", "mse": 0.17333, "label": "+0.26%"},  # Out-of-the-box stagnation
            {"name": "Tuned Vanilla DB\n(β=0.80)", "mse": 0.17159, "label": "-0.75%"},
            {"name": "Canonical ArctanDB\n(α=0.08, β=0.50)", "mse": 0.17305, "label": "+0.10%"},
            {"name": "Tuned ArctanDB\n(α=0.08, β=0.90) ★", "mse": 0.17102, "label": "-1.08%"},
        ],
    },
}

STAGE_COLORS = [
    "#7F8C8D",  # 1. Pure Arctan (xPatch Baseline) - Grey
    "#E74C3C",  # 2. Canonical Vanilla DBLoss - Muted Red/Orange (Out-of-the-box failure)
    "#5DADE2",  # 3. Tuned Vanilla DBLoss - Light Blue (DBLoss alone)
    "#34495E",  # 4. Canonical ArctanDB - Slate (Hybrid loss before tuning)
    "#1B4F72",  # 5. Tuned ArctanDB - Royal Blue (Final winning combination)
]


def plot_ablation_progression():
    datasets = ["ETTh1", "ETTh2", "ETTm2"]
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.6), dpi=300)
    fig.patch.set_facecolor("#ffffff")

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
        ax.axhline(base_mse, color="#C0392B", linestyle="--", linewidth=1.4, alpha=0.9, zorder=2)

        # Dynamic y-axis scaling
        min_val = min(mses)
        max_val = max(mses)
        span = max_val - min_val
        y_min = min_val - 0.75 * span
        y_max = max_val + 0.55 * span
        ax.set_ylim(y_min, y_max)

        # Annotations on bars
        for bar_idx, bar in enumerate(bars):
            val = mses[bar_idx]
            d_pct = ((val - base_mse) / base_mse) * 100.0
            is_joint = (bar_idx == 4)
            is_worse = (d_pct > 0.05)

            if bar_idx == 0:
                txt = f"{val:.4f}\n(Baseline)"
                color = "#333333"
                weight = "semibold"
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
                fontsize=8.5,
                fontweight=weight,
                color=color,
                zorder=4,
            )

        ax.set_title(info["title"], fontsize=12.5, fontweight="bold", pad=14, color="#1B2631")
        ax.set_xticks(range(5))
        ax.set_xticklabels(stage_names, fontsize=8.0, fontweight="medium", rotation=0)

        if idx == 0:
            ax.set_ylabel("Average Test MSE (Lower is Better)", fontsize=11, fontweight="bold")
        ax.grid(axis="y", linestyle=":", alpha=0.65, zorder=1)

        # Out-of-the-box failure note on ETTh2
        if ds == "ETTh2":
            ax.annotate(
                "Vanilla DBLoss\nDegrades (+0.38%)",
                xy=(1, mses[1]),
                xytext=(1.0, y_max - 0.22 * (y_max - y_min)),
                arrowprops=dict(facecolor="#C0392B", arrowstyle="->", lw=1.2),
                fontsize=7.8,
                fontweight="bold",
                color="#922B21",
                ha="center",
                bbox=dict(boxstyle="round,pad=0.25", facecolor="#FDEDEC", edgecolor="#F5B7B1", alpha=0.9),
                zorder=5,
            )

    fig.suptitle(
        "Ablation Progression: From Vanilla DBLoss Failure to Tuned ArctanDB Superiority (H=96)",
        fontsize=14.5,
        fontweight="bold",
        color="#0E1B2B",
        y=1.02,
    )
    plt.tight_layout()

    for fmt in ["png", "pdf"]:
        out_path = OUT_DIR / f"plot1_full_ablation_progression.{fmt}"
        plt.savefig(out_path, bbox_inches="tight", dpi=300)
        print(f"[Done] Saved: {out_path}")

    artifact_dir = Path("/home/j/j_elbeti/.gemini/antigravity-cli/brain/ff49aa56-369d-4ca3-893f-837c5a15564f")
    if artifact_dir.exists():
        import shutil
        shutil.copy(OUT_DIR / "plot1_full_ablation_progression.png", artifact_dir / "plot1_full_ablation_progression.png")
        print(f"[Done] Copied to artifact directory: {artifact_dir / 'plot1_full_ablation_progression.png'}")
    plt.close()


if __name__ == "__main__":
    plot_ablation_progression()

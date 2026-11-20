#!/usr/bin/env python3
"""
Plot 5: Master Cross-Dataset Landscape Figure (Publication & Presentation Grade).
Clean, professional bar chart of % Change in Test MSE vs. Pure Arctan Baseline.
No text boxes or narrative clutter.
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

DATASET_SUMMARY = [
    {
        "name": "Solar Energy (10-min, 137 ch)",
        "delta_pct": -6.20,
    },
    {
        "name": "ETTh1 (Hourly, 7 ch)",
        "delta_pct": -2.43,
    },
    {
        "name": "ETTh2 (Hourly, 7 ch)",
        "delta_pct": -1.71,
    },
    {
        "name": "ETTm2 (15-min, 7 ch)",
        "delta_pct": -1.08,
    },
    {
        "name": "Weather (10-min, 21 ch)",
        "delta_pct": -0.64,
    },
    {
        "name": "Exchange Rate (Daily, 8 ch)",
        "delta_pct": -0.44,
    },
    {
        "name": "ETTm1 (15-min, 7 ch)",
        "delta_pct": +0.56,
    },
    {
        "name": "ILI (Weekly, 7 ch)",
        "delta_pct": +2.43,
    },
]


def plot_cross_dataset_landscape():
    df = pd.DataFrame(DATASET_SUMMARY)
    
    # Sort so best performance is at the top
    df = df.sort_values("delta_pct", ascending=True).reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(10, 5.2), dpi=300)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")

    # Professional color palette: Muted Navy for improvements, Subdued Rust Red for degradation
    colors = ["#2b5c8f" if x < 0 else "#c44e52" for x in df["delta_pct"]]

    y_pos = np.arange(len(df))
    bars = ax.barh(
        y_pos,
        df["delta_pct"],
        color=colors,
        height=0.55,
        edgecolor="none",
        zorder=3,
    )

    # Invert so best performer (-6.20%) is at the top
    ax.invert_yaxis()

    # Clean reference line at 0.0%
    ax.axvline(0.0, color="#333333", linestyle="-", linewidth=0.9, zorder=4)

    # Set labels
    ax.set_yticks(y_pos)
    ax.set_yticklabels(df["name"], fontsize=10, color="#222222")

    # Add clean numerical labels next to each bar
    for bar in bars:
        w = bar.get_width()
        y = bar.get_y() + bar.get_height() / 2.0
        if w < 0:
            ax.text(
                w - 0.15, y, f"{w:.2f}%",
                ha="right", va="center",
                fontsize=9.5, fontweight="semibold", color="#2b5c8f"
            )
        else:
            ax.text(
                w + 0.15, y, f"+{w:.2f}%",
                ha="left", va="center",
                fontsize=9.5, fontweight="semibold", color="#c44e52"
            )

    ax.set_xlabel("% Change in Test MSE vs. Baseline (Lower is Better)", fontsize=10.5, labelpad=8, color="#222222")
    ax.set_xlim(-7.8, 3.8)
    
    # Style spines and grid
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color("#888888")
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", colors="#444444")
    ax.grid(axis="x", linestyle="--", alpha=0.35, color="#888888", zorder=1)

    ax.set_title("Relative Forecasting Error Across Datasets (% Δ Test MSE)", fontsize=12, fontweight="bold", pad=14, color="#111111")
    plt.tight_layout()

    for fmt in ["png", "pdf"]:
        out_path = OUT_DIR / f"plot5_all_datasets_landscape.{fmt}"
        plt.savefig(out_path, bbox_inches="tight", dpi=300)
        print(f"[Done] Saved: {out_path}")

    # Copy to artifact directory
    for art_path in [
        Path("/home/jamal/snap/antigravity-cli/common/.gemini/antigravity-cli/brain/6ffc7ba2-3969-4626-b971-5f879b72fb22"),
        Path("/home/j/j_elbeti/.gemini/antigravity-cli/brain/ff49aa56-369d-4ca3-893f-837c5a15564f"),
    ]:
        if art_path.exists():
            import shutil
            shutil.copy(OUT_DIR / "plot5_all_datasets_landscape.png", art_path / "plot5_all_datasets_landscape.png")
            print(f"[Done] Copied to artifact directory: {art_path / 'plot5_all_datasets_landscape.png'}")
    plt.close()


if __name__ == "__main__":
    plot_cross_dataset_landscape()

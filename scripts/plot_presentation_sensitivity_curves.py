#!/usr/bin/env python3
"""
Plot 7: 1D Alpha & Beta Sensitivity Curves (Publication & Presentation Grade).
Clean 2x3 panel layout showing:
- Row 1: Smoothing factor alpha sensitivity (fixed beta=0.50)
- Row 2: Loss weight beta sensitivity (fixed alpha=0.08)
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

DATASETS = ["ETTh1", "ETTh2", "ETTm2"]
ALPHAS = [0.01, 0.03, 0.05, 0.08, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50]
BETAS = [0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90]

BASELINES = {
    "ETTh1": 0.38110,
    "ETTh2": 0.28677,
    "ETTm2": 0.17288,
}

ALPHA_DATA = {
    "ETTh1": [0.38669, 0.37956, 0.37759, 0.37666, 0.37644, 0.37605, 0.37609, 0.37602, 0.37611, 0.37655],
    "ETTh2": [0.28960, 0.28675, 0.28686, 0.28686, 0.28676, 0.28635, 0.28608, 0.28650, 0.28533, 0.28548],
    "ETTm2": [0.17494, 0.17377, 0.17318, 0.17305, 0.17355, 0.17316, 0.17382, 0.17318, 0.17347, 0.17402],
}

BETA_DATA = {
    "ETTh1": [0.39916, 0.39281, 0.38464, 0.38069, 0.37833, 0.37666, 0.37524, 0.37412, 0.37386, 0.37515],
    "ETTh2": [0.29150, 0.28916, 0.28794, 0.28715, 0.28824, 0.28686, 0.28515, 0.28325, 0.28187, 0.28277],
    "ETTm2": [0.17490, 0.17452, 0.17413, 0.17391, 0.17374, 0.17305, 0.17290, 0.17263, 0.17230, 0.17102],
}

TITLES = {
    "ETTh1": "ETTh1 (Hourly)",
    "ETTh2": "ETTh2 (Hourly)",
    "ETTm2": "ETTm2 (15-min)",
}


def plot_presentation_sensitivity():
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5), dpi=300)
    fig.patch.set_facecolor("#ffffff")

    # ROW 1: Alpha Sensitivity
    for idx, ds in enumerate(DATASETS):
        ax = axes[0, idx]
        ax.set_facecolor("#ffffff")
        base = BASELINES[ds]
        mses = np.array(ALPHA_DATA[ds])
        pct_deltas = ((mses - base) / base) * 100.0

        ax.axhline(0.0, color="#444444", linestyle="--", linewidth=1.2, label="Pure Arctan (Baseline)", zorder=2)

        ax.plot(
            ALPHAS, pct_deltas,
            color="#2b5c8f", linestyle="-", linewidth=2.0, marker="o", markersize=6,
            label="ArctanDBLoss (Fixed β=0.50)", zorder=3
        )

        best_i = np.argmin(pct_deltas)
        best_a = ALPHAS[best_i]
        best_pct = pct_deltas[best_i]
        ax.scatter([best_a], [best_pct], color="#c44e52", s=110, marker="*", zorder=4,
                   label=f"Min: α={best_a} ({best_pct:.2f}%)")

        ax.set_title(f"{TITLES[ds]}: Smoothing Factor α", fontsize=11, fontweight="bold", pad=8, color="#111111")
        ax.set_xticks(ALPHAS)
        ax.set_xticklabels([f"{a:.2f}" for a in ALPHAS], rotation=40, fontsize=8.5)
        ax.set_xlabel("EMA Factor α", fontsize=9.5, labelpad=5, color="#222222")

        if idx == 0:
            ax.set_ylabel("% Δ Test MSE vs. Baseline", fontsize=9.5, labelpad=6, color="#222222")
            ax.legend(loc="upper right", fontsize=8.0, frameon=True, facecolor="#ffffff", edgecolor="#cccccc")

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#888888")
        ax.spines["bottom"].set_color("#888888")
        ax.grid(True, linestyle="--", alpha=0.35, color="#888888")

    # ROW 2: Beta Sensitivity
    for idx, ds in enumerate(DATASETS):
        ax = axes[1, idx]
        ax.set_facecolor("#ffffff")
        base = BASELINES[ds]
        mses = np.array(BETA_DATA[ds])
        pct_deltas = ((mses - base) / base) * 100.0

        ax.axhline(0.0, color="#444444", linestyle="--", linewidth=1.2, label="Pure Arctan (Baseline)", zorder=2)

        ax.plot(
            BETAS, pct_deltas,
            color="#2b5c8f", linestyle="-", linewidth=2.0, marker="s", markersize=6,
            label="ArctanDBLoss (Fixed α=0.08)", zorder=3
        )

        best_i = np.argmin(pct_deltas)
        best_b = BETAS[best_i]
        best_pct = pct_deltas[best_i]
        ax.scatter([best_b], [best_pct], color="#c44e52", s=110, marker="*", zorder=4,
                   label=f"Min: β={best_b} ({best_pct:.2f}%)")

        ax.set_title(f"{TITLES[ds]}: Loss Weight β", fontsize=11, fontweight="bold", pad=8, color="#111111")
        ax.set_xticks(BETAS)
        ax.set_xticklabels([f"{b:.2f}" for b in BETAS], rotation=40, fontsize=8.5)
        ax.set_xlabel("Loss Weight β (Seasonal Weight)", fontsize=9.5, labelpad=5, color="#222222")

        if idx == 0:
            ax.set_ylabel("% Δ Test MSE vs. Baseline", fontsize=9.5, labelpad=6, color="#222222")
            ax.legend(loc="upper right", fontsize=8.0, frameon=True, facecolor="#ffffff", edgecolor="#cccccc")

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#888888")
        ax.spines["bottom"].set_color("#888888")
        ax.grid(True, linestyle="--", alpha=0.35, color="#888888")

    fig.suptitle("Hyperparameter Sensitivity: Smoothing Factor α and Loss Weight β (% Δ Test MSE)", fontsize=13, fontweight="bold", color="#111111", y=0.99)
    plt.tight_layout()

    for fmt in ["png", "pdf"]:
        out_path = OUT_DIR / f"plot7_alpha_beta_sensitivity_curves.{fmt}"
        plt.savefig(out_path, bbox_inches="tight", dpi=300)
        print(f"[Done] Saved: {out_path}")

    for art_path in [
        Path("/home/jamal/snap/antigravity-cli/common/.gemini/antigravity-cli/brain/6ffc7ba2-3969-4626-b971-5f879b72fb22"),
        Path("/home/j/j_elbeti/.gemini/antigravity-cli/brain/ff49aa56-369d-4ca3-893f-837c5a15564f"),
    ]:
        if art_path.exists():
            import shutil
            shutil.copy(OUT_DIR / "plot7_alpha_beta_sensitivity_curves.png", art_path / "plot7_alpha_beta_sensitivity_curves.png")
            print(f"[Done] Copied to artifact directory: {art_path / 'plot7_alpha_beta_sensitivity_curves.png'}")
    plt.close()


if __name__ == "__main__":
    plot_presentation_sensitivity()

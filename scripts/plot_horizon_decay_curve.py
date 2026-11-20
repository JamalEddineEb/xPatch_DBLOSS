#!/usr/bin/env python3
"""
Plot 3: Multi-Horizon Forecasting Performance across H in {96, 192, 336, 720}.
Clean, professional 2x3 panel layout for presentation slides.
No bulky callouts or narrative text boxes.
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

DECAY_DATA = {
    "ETTh1": {
        "title": "ETTh1 (Hourly)",
        "horizons": [96, 192, 336, 720],
        "baseline_mse": [0.38110, 0.41005, 0.43368, 0.45614],
        "vanilla_db_mse": [0.37434, 0.40451, 0.44626, 0.45021],
        "canonical_adb_mse": [0.37666, 0.41772, 0.43085, 0.45325],
        "tuned_adb_mse": [0.37184, 0.44060, 0.42743, 0.44862],
    },
    "ETTh2": {
        "title": "ETTh2 (Hourly)",
        "horizons": [96, 192, 336, 720],
        "baseline_mse": [0.28677, 0.35271, 0.37210, 0.39590],
        "vanilla_db_mse": [0.28787, 0.34810, 0.38780, 0.42480],
        "canonical_adb_mse": [0.28686, 0.35157, 0.38730, 0.42280],
        "tuned_adb_mse": [0.28537, 0.34151, 0.36960, 0.38580],
    },
    "ETTm2": {
        "title": "ETTm2 (15-min)",
        "horizons": [96, 192, 336, 720],
        "baseline_mse": [0.17288, 0.21920, 0.27370, 0.35420],
        "vanilla_db_mse": [0.17333, 0.21740, 0.27040, 0.35610],
        "canonical_adb_mse": [0.17305, 0.21740, 0.27070, 0.35570],
        "tuned_adb_mse": [0.17102, 0.21520, 0.26620, 0.34800],
    },
    "ETTm1": {
        "title": "ETTm1 (15-min)",
        "horizons": [96, 192, 336, 720],
        "baseline_mse": [0.31535, 0.33627, 0.36739, 0.43052],
        "vanilla_db_mse": None,
        "canonical_adb_mse": [0.32077, 0.33241, 0.36080, 0.42669],
        "tuned_adb_mse": [0.31712, 0.32762, 0.35816, 0.41765],
    },
    "Weather": {
        "title": "Weather (10-min, 21 vars)",
        "horizons": [96, 192, 336, 720],
        "baseline_mse": [0.16485, 0.19229, 0.23979, 0.32553],
        "vanilla_db_mse": None,
        "canonical_adb_mse": [0.16472, 0.18745, 0.23822, 0.32169],
        "tuned_adb_mse": [0.16379, 0.18740, 0.23822, 0.31446],
    },
    "Solar": {
        "title": "Solar Energy (10-min, 137 vars)",
        "horizons": [96, 192],
        "baseline_mse": [0.23715, 0.18616],
        "vanilla_db_mse": None,
        "canonical_adb_mse": [0.23102, 0.17904],
        "tuned_adb_mse": [0.22245, 0.17808],
    },
}


def plot_horizon_decay():
    datasets = ["ETTh1", "ETTh2", "ETTm2", "ETTm1", "Weather", "Solar"]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5), dpi=300)
    fig.patch.set_facecolor("#ffffff")

    for idx, ds in enumerate(datasets):
        ax = axes[idx // 3, idx % 3]
        ax.set_facecolor("#ffffff")
        d = DECAY_DATA[ds]
        horizs = d["horizons"]

        base = np.array(d["baseline_mse"])
        c_adb = np.array(d["canonical_adb_mse"])
        t_adb = np.array(d["tuned_adb_mse"])

        c_adb_pct = ((c_adb - base) / base) * 100.0
        t_adb_pct = ((t_adb - base) / base) * 100.0

        # Baseline reference line
        ax.axhline(0.0, color="#444444", linestyle="--", linewidth=1.2, label="Pure Arctan (Baseline)", zorder=2)

        # Vanilla DBLoss if available
        if d["vanilla_db_mse"] is not None:
            v_db = np.array(d["vanilla_db_mse"])
            v_db_pct = ((v_db - base) / base) * 100.0
            ax.plot(
                horizs, v_db_pct,
                color="#c44e52", linestyle="-", linewidth=1.8, marker="s", markersize=5.5,
                label="Vanilla DBLoss (α=0.08, β=0.50)", zorder=3
            )

        # Canonical ArctanDB
        ax.plot(
            horizs, c_adb_pct,
            color="#757575", linestyle=":", linewidth=1.8, marker="^", markersize=6,
            label="Canonical ArctanDB (α=0.08, β=0.50)", zorder=4
        )

        # Tuned ArctanDB
        ax.plot(
            horizs, t_adb_pct,
            color="#2b5c8f", linestyle="-", linewidth=2.4, marker="o", markersize=7,
            label="Tuned ArctanDB (α*, β*)", zorder=5
        )

        ax.set_title(d["title"], fontsize=11, fontweight="bold", pad=8, color="#111111")
        ax.set_xticks(horizs)
        ax.set_xticklabels([f"H={h}" for h in horizs], fontsize=9)
        ax.set_xlabel("Forecast Horizon H", fontsize=9.5, labelpad=5, color="#222222")

        if idx % 3 == 0:
            ax.set_ylabel("% Δ Test MSE vs. Baseline", fontsize=9.5, labelpad=6, color="#222222")

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#888888")
        ax.spines["bottom"].set_color("#888888")
        ax.grid(True, linestyle="--", alpha=0.35, color="#888888")

        if idx == 0:
            ax.legend(loc="upper left", fontsize=8.0, frameon=True, facecolor="#ffffff", edgecolor="#cccccc")

    fig.suptitle("Forecasting Performance Across Prediction Horizons (% Δ Test MSE)", fontsize=13, fontweight="bold", color="#111111", y=0.99)
    plt.tight_layout()

    for fmt in ["png", "pdf"]:
        out_path = OUT_DIR / f"plot3_horizon_decay_curve.{fmt}"
        plt.savefig(out_path, bbox_inches="tight", dpi=300)
        print(f"[Done] Saved: {out_path}")

    # Copy to artifact directory
    for art_path in [
        Path("/home/jamal/snap/antigravity-cli/common/.gemini/antigravity-cli/brain/6ffc7ba2-3969-4626-b971-5f879b72fb22"),
        Path("/home/j/j_elbeti/.gemini/antigravity-cli/brain/ff49aa56-369d-4ca3-893f-837c5a15564f"),
    ]:
        if art_path.exists():
            import shutil
            shutil.copy(OUT_DIR / "plot3_horizon_decay_curve.png", art_path / "plot3_horizon_decay_curve.png")
            print(f"[Done] Copied to artifact directory: {art_path / 'plot3_horizon_decay_curve.png'}")
    plt.close()


if __name__ == "__main__":
    plot_horizon_decay()

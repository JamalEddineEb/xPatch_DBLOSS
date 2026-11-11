#!/usr/bin/env python3
import json
import glob
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

def make_heatmap():
    # Rows: Loss Types
    losses = ["Orig DBLoss", "ArctanDBLoss", "Decomp L1"]
    # Cols: Betas
    betas = ["0.50", "0.70", "0.80", "0.90"]

    # Test MSE and MAE matrices on ETTh2 (H=96)
    # Baseline Pure Arctan: MSE = 0.28492, MAE = 0.33169
    baseline_mse = 0.28492
    baseline_mae = 0.33169

    mse_data = np.array([
        [0.28787, np.nan,  0.28271, 0.28932],  # Orig DBLoss
        [0.28791, 0.28429, 0.28318, 0.28259],  # ArctanDBLoss
        [0.28438, 0.28382, 0.28400, 0.28363],  # Decomp L1
    ])

    mae_data = np.array([
        [0.33266, np.nan,  0.33155, 0.33676],  # Orig DBLoss
        [0.33575, 0.33250, 0.33183, 0.33129],  # ArctanDBLoss
        [0.33112, 0.32981, 0.32988, 0.33063],  # Decomp L1
    ])

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f"ETTh2 (H=96) Test Performance: Loss Type vs Beta\n(Baseline Pure Arctan: MSE={baseline_mse:.5f}, MAE={baseline_mae:.5f})", 
                 fontsize=14, fontweight="bold")

    # Heatmap 1: MSE
    im1 = axes[0].imshow(mse_data, cmap="YlGn_r", vmin=0.2820, vmax=0.2895)
    axes[0].set_title("Test Normalized MSE (Lower is Better)", fontsize=12, fontweight="bold")
    axes[0].set_xticks(range(len(betas)))
    axes[0].set_xticklabels([f"β = {b}" for b in betas], fontsize=11)
    axes[0].set_yticks(range(len(losses)))
    axes[0].set_yticklabels(losses, fontsize=11, fontweight="bold")

    for i in range(len(losses)):
        for j in range(len(betas)):
            val = mse_data[i, j]
            if not np.isnan(val):
                diff = val - baseline_mse
                diff_str = f"({diff:+.5f})"
                bold = "bold" if val < baseline_mse else "normal"
                color = "white" if val < 0.2835 else "black"
                text = f"{val:.5f}\n{diff_str}"
                axes[0].text(j, i, text, ha="center", va="center", color=color, fontsize=10, fontweight=bold)
            else:
                axes[0].text(j, i, "N/A", ha="center", va="center", color="gray", fontsize=10)

    fig.colorbar(im1, ax=axes[0], fraction=0.046, pad=0.04)

    # Heatmap 2: MAE
    im2 = axes[1].imshow(mae_data, cmap="YlGn_r", vmin=0.3295, vmax=0.3370)
    axes[1].set_title("Test Normalized MAE (Lower is Better)", fontsize=12, fontweight="bold")
    axes[1].set_xticks(range(len(betas)))
    axes[1].set_xticklabels([f"β = {b}" for b in betas], fontsize=11)
    axes[1].set_yticks(range(len(losses)))
    axes[1].set_yticklabels(losses, fontsize=11, fontweight="bold")

    for i in range(len(losses)):
        for j in range(len(betas)):
            val = mae_data[i, j]
            if not np.isnan(val):
                diff = val - baseline_mae
                diff_str = f"({diff:+.5f})"
                bold = "bold" if val < baseline_mae else "normal"
                color = "white" if val < 0.3310 else "black"
                text = f"{val:.5f}\n{diff_str}"
                axes[1].text(j, i, text, ha="center", va="center", color=color, fontsize=10, fontweight=bold)
            else:
                axes[1].text(j, i, "N/A", ha="center", va="center", color="gray", fontsize=10)

    fig.colorbar(im2, ax=axes[1], fraction=0.046, pad=0.04)

    plt.tight_layout()
    out_path = Path("figures/etth2_loss_vs_beta_heatmap.png")
    plt.savefig(out_path, dpi=200)
    print(f"[Saved Heatmap to {out_path}]")

def make_clean_diagnostic_plot():
    # Only load ETTh2 runs!
    targets = {
        "Pure Arctan (Baseline)": "diagnostics/Arctan_h96.json",
        "Orig DBLoss (beta=0.80)": "diagnostics/ETTh2_DBLoss_b0.8_h96.json",
        "ArctanDBLoss (beta=0.90)": "diagnostics/ETTh2_ArctanDBLoss_b0.9_h96.json",
        "Decomp L1 (beta=0.90)": "diagnostics/DBLoss_L1_Decay_b0.9_h96.json",
    }

    runs = {}
    for label, path in targets.items():
        if Path(path).exists():
            with open(path) as f:
                runs[label] = json.load(f)

    if not runs:
        print("No ETTh2 diagnostic runs found.")
        return

    colors = {
        "Pure Arctan (Baseline)": "#333333",
        "Orig DBLoss (beta=0.80)": "#D55E00",
        "ArctanDBLoss (beta=0.90)": "#0072B2",
        "Decomp L1 (beta=0.90)": "#009E73",
    }
    markers = {
        "Pure Arctan (Baseline)": "x",
        "Orig DBLoss (beta=0.80)": "s",
        "ArctanDBLoss (beta=0.90)": "o",
        "Decomp L1 (beta=0.90)": "^",
    }

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    fig.suptitle("ETTh2 (H=96) Clean Validation Diagnostics Comparison", fontsize=15, fontweight="bold")

    metrics = [
        ("val_global_arctan", "Val Global Arctan Loss (Early Stopping Criterion)", axes[0, 0]),
        ("val_global_mse", "Val Global MSE", axes[0, 1]),
        ("val_season_arctan", "Val Season Arctan Loss", axes[1, 0]),
        ("val_trend_arctan", "Val Trend Arctan Loss", axes[1, 1]),
    ]

    for key, title, ax in metrics:
        for label, data in runs.items():
            epochs = [d["epoch"] for d in data]
            vals = [d.get(key, None) for d in data]
            c = colors.get(label, "#555555")
            m = markers.get(label, "o")
            ax.plot(epochs, vals, marker=m, label=label, color=c, linewidth=2, markersize=5)

        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_xlabel("Epoch", fontsize=10)
        ax.grid(True, linestyle="--", alpha=0.6)
        ax.legend(fontsize=9)

    plt.tight_layout()
    out_path = Path("figures/etth2_clean_diagnostic.png")
    plt.savefig(out_path, dpi=200)
    print(f"[Saved Clean Diagnostic Plot to {out_path}]")

if __name__ == "__main__":
    make_heatmap()
    make_clean_diagnostic_plot()

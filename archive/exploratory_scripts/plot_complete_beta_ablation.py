#!/usr/bin/env python3
import glob
import json
import os
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

def find_metrics(loss, beta, dataset="ETTh2", horizon=96):
    pat = f"result/ab/BetaSweep/{loss}_b{beta}/{dataset}/*test_report*.csv"
    files = glob.glob(pat)
    if not files:
        # Fallback to other directories if existing
        alt_pat = f"result/ab/{loss}_b{beta}/{dataset}/*test_report*.csv"
        files = glob.glob(alt_pat)
    for f in sorted(files, reverse=True):
        try:
            df = pd.read_csv(f)
            strat = json.loads(df["strategy_args"].iloc[0])
            if strat.get("horizon") == horizon:
                mse = float(df[df["metric_name"] == "mse_norm"].iloc[0, 2])
                mae = float(df[df["metric_name"] == "mae_norm"].iloc[0, 2])
                return mse, mae
        except Exception:
            pass
    return None, None

def main():
    losses = ["DBLoss", "ArctanDBLoss", "DBLoss_L1_Decay"]
    loss_labels = ["Orig DBLoss", "ArctanDBLoss", "Decomp L1"]
    betas = ["0.10", "0.30", "0.50", "0.70", "0.80", "0.85", "0.90", "0.95"]
    beta_vals = [float(b) for b in betas]

    # Baseline Pure Arctan on ETTh2 (H=96)
    baseline_mse = 0.28492
    baseline_mae = 0.33169

    # Try to find baseline report dynamically if available
    arc_files = glob.glob("result/Arctan/ETTh2/*test_report*.csv")
    for f in arc_files:
        try:
            df = pd.read_csv(f)
            strat = json.loads(df["strategy_args"].iloc[0])
            if strat.get("horizon") == 96:
                baseline_mse = float(df[df["metric_name"] == "mse_norm"].iloc[0, 2])
                baseline_mae = float(df[df["metric_name"] == "mae_norm"].iloc[0, 2])
                break
        except Exception:
            pass

    mse_matrix = np.full((len(losses), len(betas)), np.nan)
    mae_matrix = np.full((len(losses), len(betas)), np.nan)

    records = []
    for i, loss in enumerate(losses):
        for j, b in enumerate(betas):
            mse, mae = find_metrics(loss, b)
            mse_matrix[i, j] = mse if mse is not None else np.nan
            mae_matrix[i, j] = mae if mae is not None else np.nan
            records.append({
                "loss": loss_labels[i],
                "beta": float(b),
                "mse": mse,
                "mae": mae,
                "beats_arctan_mse": (mse < baseline_mse) if mse is not None else False,
                "diff_mse": (mse - baseline_mse) if mse is not None else np.nan
            })

    df_records = pd.DataFrame(records)
    os.makedirs("figures", exist_ok=True)
    df_records.to_csv("figures/beta_ablation_table.csv", index=False)
    print("Saved figures/beta_ablation_table.csv")

    # 1. Plot Heatmaps
    fig, axes = plt.subplots(1, 2, figsize=(16, 5), dpi=300)
    fig.suptitle(f"ETTh2 (H=96) Beta Ablation Matrix Across Decomposition Losses\n(Baseline Pure Arctan: MSE={baseline_mse:.5f}, MAE={baseline_mae:.5f})",
                 fontsize=14, fontweight="bold")

    # MSE Heatmap
    im1 = axes[0].imshow(mse_matrix, cmap="YlGn_r", vmin=0.2815, vmax=0.2895)
    axes[0].set_title("Normalized MSE (Lower is Better)", fontsize=12, fontweight="bold")
    axes[0].set_xticks(range(len(betas)))
    axes[0].set_xticklabels([f"β={b}" for b in betas], fontsize=10)
    axes[0].set_yticks(range(len(losses)))
    axes[0].set_yticklabels(loss_labels, fontsize=11, fontweight="bold")

    for i in range(len(losses)):
        for j in range(len(betas)):
            val = mse_matrix[i, j]
            if not np.isnan(val):
                diff = val - baseline_mse
                bold = "bold" if val < baseline_mse else "normal"
                color = "white" if val < 0.2835 else "black"
                text = f"{val:.5f}\n({diff:+.5f})"
                axes[0].text(j, i, text, ha="center", va="center", color=color, fontsize=8.5, fontweight=bold)
            else:
                axes[0].text(j, i, "N/A", ha="center", va="center", color="gray", fontsize=9)

    fig.colorbar(im1, ax=axes[0], fraction=0.046, pad=0.04)

    # MAE Heatmap
    im2 = axes[1].imshow(mae_matrix, cmap="YlGn_r", vmin=0.3290, vmax=0.3370)
    axes[1].set_title("Normalized MAE (Lower is Better)", fontsize=12, fontweight="bold")
    axes[1].set_xticks(range(len(betas)))
    axes[1].set_xticklabels([f"β={b}" for b in betas], fontsize=10)
    axes[1].set_yticks(range(len(losses)))
    axes[1].set_yticklabels(loss_labels, fontsize=11, fontweight="bold")

    for i in range(len(losses)):
        for j in range(len(betas)):
            val = mae_matrix[i, j]
            if not np.isnan(val):
                diff = val - baseline_mae
                bold = "bold" if val < baseline_mae else "normal"
                color = "white" if val < 0.3310 else "black"
                text = f"{val:.5f}\n({diff:+.5f})"
                axes[1].text(j, i, text, ha="center", va="center", color=color, fontsize=8.5, fontweight=bold)
            else:
                axes[1].text(j, i, "N/A", ha="center", va="center", color="gray", fontsize=9)

    fig.colorbar(im2, ax=axes[1], fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig("figures/beta_ablation_heatmap.png", bbox_inches="tight")
    print("Saved figures/beta_ablation_heatmap.png")
    plt.close()

    # 2. Plot Curves (MSE and MAE vs Beta)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), dpi=300)
    fig.suptitle("Impact of Beta (Season vs Trend Balance) on Test Performance on ETTh2 (H=96)", fontsize=13, fontweight="bold")

    colors = ["#D55E00", "#0072B2", "#009E73"]
    markers = ["s", "o", "^"]

    # Panel (a): MSE vs Beta
    for i, label in enumerate(loss_labels):
        valid_idx = [k for k in range(len(betas)) if not np.isnan(mse_matrix[i, k])]
        if valid_idx:
            sub_b = [beta_vals[k] for k in valid_idx]
            sub_m = [mse_matrix[i, k] for k in valid_idx]
            axes[0].plot(sub_b, sub_m, marker=markers[i], label=label, color=colors[i], linewidth=2.2, markersize=7)

    axes[0].axhline(baseline_mse, color="black", linestyle="--", linewidth=1.8, label=f"Baseline Arctan ({baseline_mse:.5f})")
    axes[0].set_title("(a) Test MSE vs Beta", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Beta (Weight on Season Component)", fontsize=11)
    axes[0].set_ylabel("Test Normalized MSE", fontsize=11)
    axes[0].grid(True, linestyle="--", alpha=0.6)
    axes[0].legend(fontsize=10)

    # Panel (b): MAE vs Beta
    for i, label in enumerate(loss_labels):
        valid_idx = [k for k in range(len(betas)) if not np.isnan(mae_matrix[i, k])]
        if valid_idx:
            sub_b = [beta_vals[k] for k in valid_idx]
            sub_m = [mae_matrix[i, k] for k in valid_idx]
            axes[1].plot(sub_b, sub_m, marker=markers[i], label=label, color=colors[i], linewidth=2.2, markersize=7)

    axes[1].axhline(baseline_mae, color="black", linestyle="--", linewidth=1.8, label=f"Baseline Arctan ({baseline_mae:.5f})")
    axes[1].set_title("(b) Test MAE vs Beta", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Beta (Weight on Season Component)", fontsize=11)
    axes[1].set_ylabel("Test Normalized MAE", fontsize=11)
    axes[1].grid(True, linestyle="--", alpha=0.6)
    axes[1].legend(fontsize=10)

    plt.tight_layout()
    plt.savefig("figures/beta_ablation_curves.png", bbox_inches="tight")
    print("Saved figures/beta_ablation_curves.png")
    plt.close()

if __name__ == "__main__":
    main()

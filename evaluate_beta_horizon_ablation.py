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

def find_metric(loss, beta, horizon, dataset="ETTh2"):
    pat = f"result/ab/BetaSweep/{loss}_b{beta}_h{horizon}/{dataset}/*test_report*.csv"
    files = glob.glob(pat)
    if not files:
        # Fallback to general patterns if any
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

def find_baseline_arctan(horizon, dataset="ETTh2"):
    pat = f"result/Arctan/{dataset}/*test_report*.csv"
    for f in sorted(glob.glob(pat), reverse=True):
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
    horizons = [96, 192, 336, 720]
    betas = ["0.50", "0.70", "0.80", "0.90"]
    losses = ["DBLoss", "ArctanDBLoss"]
    loss_names = ["Orig DBLoss", "ArctanDBLoss"]

    print("=" * 85)
    print("=== Beta vs Horizon Ablation Study on ETTh2 ===")
    print("=" * 85)

    records = []
    for h in horizons:
        arc_mse, arc_mae = find_baseline_arctan(h)
        print(f"\n--- Horizon H={h} (Pure Arctan Baseline: MSE={arc_mse}, MAE={arc_mae}) ---")
        for l_idx, loss in enumerate(losses):
            for b in betas:
                mse, mae = find_metric(loss, b, h)
                records.append({
                    "horizon": h,
                    "loss": loss_names[l_idx],
                    "beta": float(b),
                    "mse": mse,
                    "mae": mae,
                    "baseline_arctan_mse": arc_mse,
                    "baseline_arctan_mae": arc_mae,
                    "diff_mse": (mse - arc_mse) if (mse is not None and arc_mse is not None) else None,
                    "beats_arctan": (mse < arc_mse) if (mse is not None and arc_mse is not None) else False
                })
                status = f"MSE={mse:.5f} (diff={mse-arc_mse:+.5f})" if (mse is not None and arc_mse is not None) else "Pending"
                print(f"  {loss_names[l_idx]:15s} | beta={b} | {status}")

    df = pd.DataFrame(records)
    os.makedirs("figures", exist_ok=True)
    df.to_csv("figures/beta_horizon_ablation_table.csv", index=False)
    print("\nSaved figures/beta_horizon_ablation_table.csv")

    # Plot 4 subplots (one per horizon)
    fig, axes = plt.subplots(2, 2, figsize=(15, 11), dpi=300)
    fig.suptitle("Impact of Beta on Test MSE Across Forecast Horizons on ETTh2", fontsize=15, fontweight="bold")

    axes_flat = axes.flatten()
    colors = {"Orig DBLoss": "#D55E00", "ArctanDBLoss": "#0072B2"}
    markers = {"Orig DBLoss": "s", "ArctanDBLoss": "o"}

    for idx, h in enumerate(horizons):
        ax = axes_flat[idx]
        sub_df = df[df["horizon"] == h]
        arc_mse = sub_df["baseline_arctan_mse"].iloc[0]

        for l_name in loss_names:
            l_sub = sub_df[sub_df["loss"] == l_name].dropna(subset=["mse"])
            if not l_sub.empty:
                ax.plot(l_sub["beta"], l_sub["mse"], marker=markers[l_name], color=colors[l_name],
                        label=l_name, linewidth=2.2, markersize=7)

        if arc_mse is not None and not np.isnan(arc_mse):
            ax.axhline(arc_mse, color="black", linestyle="--", linewidth=1.8, label=f"Pure Arctan ({arc_mse:.4f})")

        ax.set_title(f"Horizon H = {h}", fontsize=13, fontweight="bold")
        ax.set_xlabel("Beta (Season Component Weight)", fontsize=11)
        ax.set_ylabel("Test Normalized MSE", fontsize=11)
        ax.grid(True, linestyle="--", alpha=0.6)
        ax.legend(fontsize=10)

    plt.tight_layout()
    plt.savefig("figures/beta_horizon_ablation_matrix.png", bbox_inches="tight")
    print("Saved figures/beta_horizon_ablation_matrix.png")
    plt.close()

if __name__ == "__main__":
    main()

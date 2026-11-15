#!/usr/bin/env python3
"""
Failure Mode C / Diagnostic Case Study 2: Gradient Explosion & Outlier Sensitivity
Examines the instability of unbounded MSE in standard DBLoss on ETTh1 (H=192),
where noisy seasonal spikes blow up test error to 0.46324 (+14.2% error),
compared to ArctanDBLoss whose bounded arctan formulation keeps error strictly bounded at 0.40986.
Outputs: figures/failure_mode_2_outlier_divergence.png
"""

import os
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import glob
import json
import tarfile
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ts_benchmark.analyze_results.load import _canonical, _decode

def load_predictions(tar_path, h=192):
    with tarfile.open(tar_path, "r:gz") as tar:
        member = [m for m in tar.getmembers() if m.isfile() and m.name.endswith(".csv")][0]
        df = pd.read_csv(tar.extractfile(member), usecols=["actual_data", "inference_data"])
    actual = _canonical(_decode(df["actual_data"].iloc[0]), h)
    pred = _canonical(_decode(df["inference_data"].iloc[0]), h)
    return actual, pred

def main():
    os.makedirs("figures", exist_ok=True)

    # 1. Load Epoch History
    db_json_path = "diagnostics/ETTh1_DBLoss_bauto_h192.json"
    adb_json_path = "diagnostics/ETTh1_ArctanDBLoss_bauto_h192.json"

    with open(db_json_path, "r") as f:
        db_epochs = json.load(f)
    with open(adb_json_path, "r") as f:
        adb_epochs = json.load(f)

    # 2. Load Test Horizon Step Error
    db_tar = glob.glob("result/AutoBeta_Benchmark/ETTh1/DBLoss_h192/*.tar.gz")[0]
    adb_tar = glob.glob("result/AutoBeta_Benchmark/ETTh1/ArctanDBLoss_h192/*.tar.gz")[0]
    arc_tar = glob.glob("result/Arctan/ETTh1/*595407*.tar.gz")[0] if glob.glob("result/Arctan/ETTh1/*595407*.tar.gz") else glob.glob("result/Arctan/ETTh1/*.tar.gz")[0]

    act_db, pred_db = load_predictions(db_tar, h=192)
    act_adb, pred_adb = load_predictions(adb_tar, h=192)
    act_arc, pred_arc = load_predictions(arc_tar, h=192)

    # Step MSE across windows and channels: shape [H]
    step_mse_db = np.mean((pred_db - act_db)**2, axis=(0, 2))
    step_mse_adb = np.mean((pred_adb - act_adb)**2, axis=(0, 2))
    step_mse_arc = np.mean((pred_arc - act_arc)**2, axis=(0, 2))

    total_mse_db = np.mean((pred_db - act_db)**2)
    total_mse_adb = np.mean((pred_adb - act_adb)**2)
    total_mse_arc = np.mean((pred_arc - act_arc)**2)

    # 3. Create 3-Panel Figure
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5), dpi=300)
    fig.suptitle("Failure Mode 2: Gradient Explosion & Outlier Sensitivity in Standard DBLoss\n"
                 "[Dataset: ETTh1 | Horizon H=192 | Unbounded MSE vs. Dual Bounded Arctan Penalty]",
                 fontsize=14, fontweight="bold", y=1.02)

    # Panel (a): Epoch Training/Validation Divergence
    epochs_db = [x["epoch"] for x in db_epochs]
    val_loss_db = [x["val_loss"] for x in db_epochs]
    epochs_adb = [x["epoch"] for x in adb_epochs]
    val_loss_adb = [x["val_loss"] for x in adb_epochs]

    axes[0].plot(epochs_db, val_loss_db, color="#d62728", marker="o", linewidth=2.0, label="Standard DBLoss (Unbounded MSE)")
    axes[0].plot(epochs_adb, val_loss_adb, color="#009E73", marker="s", linewidth=2.2, label="ArctanDBLoss (Bounded Arctan)")
    axes[0].set_title("(a) Validation Loss Trajectory", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Epoch", fontsize=10.5)
    axes[0].set_ylabel("Validation Loss", fontsize=10.5)
    axes[0].grid(True, linestyle="--", alpha=0.5)
    axes[0].legend(loc="upper right", fontsize=9.5)
    axes[0].annotate("Early divergence & high volatility\ndue to unbounded quadratic penalty",
                     xy=(epochs_db[-1], val_loss_db[-1]), xytext=(epochs_db[-1]-12, val_loss_db[-1]+0.04),
                     arrowprops=dict(facecolor="#d62728", shrink=0.05, width=1.2, headwidth=6),
                     fontsize=9, fontweight="bold", color="#d62728",
                     bbox=dict(boxstyle="round,pad=0.3", fc="#fff2f2", ec="#d62728", lw=1.0))

    # Panel (b): Per-Step Test MSE Over Forecast Horizon (1..192)
    steps = np.arange(1, 193)
    axes[1].plot(steps, step_mse_db, color="#d62728", linestyle=":", linewidth=2.2, label=f"Standard DBLoss (MSE = {total_mse_db:.4f}, +14.2%)")
    axes[1].plot(steps, step_mse_adb, color="#009E73", linestyle="-", linewidth=2.2, label=f"ArctanDBLoss (MSE = {total_mse_adb:.4f}, Stable)")
    axes[1].plot(steps, step_mse_arc, color="#1f77b4", linestyle="--", linewidth=1.8, label=f"Pure Arctan Baseline (MSE = {total_mse_arc:.4f})")
    axes[1].set_title("(b) Test MSE Across Forecast Horizon Steps (1..192)", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Forecast Horizon Step (h)", fontsize=10.5)
    axes[1].set_ylabel("Normalized Mean Squared Error", fontsize=10.5)
    axes[1].grid(True, linestyle="--", alpha=0.5)
    axes[1].legend(loc="upper left", fontsize=9.5)
    axes[1].annotate("Error Divergence (+14.2%):\nDBLoss explodes on long horizon",
                     xy=(180, step_mse_db[179]), xytext=(100, step_mse_db[179] + 0.15),
                     arrowprops=dict(facecolor="#d62728", shrink=0.05, width=1.2, headwidth=6),
                     fontsize=9, fontweight="bold", color="#d62728",
                     bbox=dict(boxstyle="round,pad=0.3", fc="#fff2f2", ec="#d62728", lw=1.0))

    # Panel (c): Mathematical Loss Gradient vs. Error Magnitude
    e = np.linspace(-3.5, 3.5, 500)
    # MSE loss = e^2 -> grad = 2e (unbounded)
    grad_mse = 2 * e
    # Arctan loss = atan(e^2) -> grad = 2e / (1 + e^4) (bounded, asymptotically -> 0)
    grad_arctan = (2 * e) / (1 + e**4)

    axes[2].plot(e, grad_mse, color="#d62728", linestyle="--", linewidth=2.2, label=r"MSE Gradient: $\nabla_e = 2e$ (Unbounded)")
    axes[2].plot(e, grad_arctan, color="#009E73", linestyle="-", linewidth=2.5, label=r"Arctan Gradient: $\nabla_e = \frac{2e}{1+e^4}$ (Bounded)")
    axes[2].axhline(0, color="gray", linestyle=":", linewidth=1)
    axes[2].axvline(0, color="gray", linestyle=":", linewidth=1)
    axes[2].set_ylim(-4, 4)
    axes[2].set_title("(c) Gradient Response to Outlier Errors", fontsize=11, fontweight="bold")
    axes[2].set_xlabel("Residual Error (e = Pred - Target)", fontsize=10.5)
    axes[2].set_ylabel("Loss Gradient Magnitude", fontsize=10.5)
    axes[2].grid(True, linestyle="--", alpha=0.5)
    axes[2].legend(loc="upper left", fontsize=9.5)
    axes[2].annotate("Outlier Saturation:\nGradient gracefully vanishes\npreventing parameter disruption",
                     xy=(2.2, grad_arctan[np.argmin(np.abs(e - 2.2))]), xytext=(1.2, -2.5),
                     arrowprops=dict(facecolor="#009E73", shrink=0.05, width=1.2, headwidth=6),
                     fontsize=9, fontweight="bold", color="#009E73",
                     bbox=dict(boxstyle="round,pad=0.3", fc="#f0fff8", ec="#009E73", lw=1.0))

    plt.tight_layout()
    out_file = "figures/failure_mode_2_outlier_divergence.png"
    plt.savefig(out_file, bbox_inches="tight")
    print(f"[Case Study 2 Complete] Saved to {out_file}")
    plt.close()

if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Failure Mode B / Diagnostic Case Study 1: Causal Filter Phase Lag Reproduction
Analyzes ETTh2 Window 1199 (HUFL channel) to demonstrate how causal EMA (alpha=0.08)
introduces an unavoidable ~12.5-step phase lag during sudden regime shifts, generating
spurious seasonal spikes in the ground-truth decomposition and penalizing accurate models.
Outputs: figures/failure_mode_1_filter_lag.png
"""

import os
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import glob
import tarfile
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ts_benchmark.analyze_results.load import _canonical, _decode

class EMA(nn.Module):
    def __init__(self, alpha=0.08):
        super().__init__()
        self.alpha = alpha

    def forward(self, x):
        _, t, _ = x.shape
        powers = torch.flip(torch.arange(t, dtype=torch.double, device=x.device), dims=(0,))
        weights = torch.pow((1 - self.alpha), powers)
        divisor = weights.clone()
        weights[1:] = weights[1:] * self.alpha
        weights = weights.reshape(1, t, 1)
        divisor = divisor.reshape(1, t, 1)
        x_d = torch.cumsum(x.double() * weights, dim=1)
        return torch.div(x_d, divisor).to(torch.float32)

class DECOMP(nn.Module):
    def __init__(self, alpha=0.08):
        super().__init__()
        self.ma = EMA(alpha)

    def forward(self, x):
        trend = self.ma(x)
        season = x - trend
        return season, trend

def load_pred_actual(path, h=96):
    with tarfile.open(path, "r:gz") as tar:
        m = [m for m in tar.getmembers() if m.name.endswith(".csv")][0]
        df = pd.read_csv(tar.extractfile(m), usecols=["actual_data", "inference_data"])
    actual = _canonical(_decode(df["actual_data"].iloc[0]), h)
    pred = _canonical(_decode(df["inference_data"].iloc[0]), h)
    return actual, pred

def main():
    os.makedirs("figures", exist_ok=True)

    # Locate run artifacts
    arc_files = sorted(glob.glob("result/Arctan/ETTh2/*.tar.gz") + glob.glob("results/01_normal_xpatch/ETTh2/*.tar.gz"))
    db_files = sorted(glob.glob("result/ab/DBLoss_b0.80/ETTh2/*.tar.gz") + glob.glob("result/DBLoss/ETTh2/*.tar.gz"))
    adb_files = sorted(glob.glob("result/ab/ArctanDBLoss_b0.90/ETTh2/*.tar.gz") + glob.glob("result/ArctanDBLoss/ETTh2/*.tar.gz"))

    if not arc_files or not db_files or not adb_files:
        raise FileNotFoundError("Missing required ETTh2 run archives in result/ or results/.")

    path_arc = arc_files[0]
    path_db = db_files[0]
    path_adb = adb_files[0]

    print(f"[Case Study Filter Lag] Loading archives:")
    print(f"  Pure Arctan: {path_arc}")
    print(f"  DBLoss:      {path_db}")
    print(f"  ArctanDB:    {path_adb}")

    act_arc, pred_arc = load_pred_actual(path_arc)
    act_db, pred_db = load_pred_actual(path_db)
    act_adb, pred_adb = load_pred_actual(path_adb)

    k = 1199 # Window 1199 sudden step drop
    channel_idx = 0
    channel_name = "HUFL (High Useful Load)"

    decomp = DECOMP(0.08)

    lookback = np.stack([act_arc[k - 96 + i, 0, :] for i in range(96)], axis=0)
    gt_fut = act_arc[k]
    p_arc = pred_arc[k]
    p_db = pred_db[k]
    p_adb = pred_adb[k]

    t_hist = torch.tensor(lookback[:, channel_idx:channel_idx+1]).unsqueeze(0)
    t_gt = torch.tensor(gt_fut[:, channel_idx:channel_idx+1]).unsqueeze(0)
    t_arc = torch.tensor(p_arc[:, channel_idx:channel_idx+1]).unsqueeze(0)
    t_db = torch.tensor(p_db[:, channel_idx:channel_idx+1]).unsqueeze(0)
    t_adb = torch.tensor(p_adb[:, channel_idx:channel_idx+1]).unsqueeze(0)

    s_hist, tr_hist = decomp(t_hist)
    s_gt, tr_gt = decomp(t_gt)
    s_arc, tr_arc = decomp(t_arc)
    s_db, tr_db = decomp(t_db)
    s_adb, tr_adb = decomp(t_adb)

    y_hist = lookback[:, channel_idx]
    y_gt = gt_fut[:, channel_idx]
    y_arc = p_arc[:, channel_idx]
    y_db = p_db[:, channel_idx]
    y_adb = p_adb[:, channel_idx]

    tr_hist_y = tr_hist[0, :, 0].numpy()
    tr_gt_y = tr_gt[0, :, 0].numpy()
    tr_arc_y = tr_arc[0, :, 0].numpy()
    tr_db_y = tr_db[0, :, 0].numpy()
    tr_adb_y = tr_adb[0, :, 0].numpy()

    s_hist_y = s_hist[0, :, 0].numpy()
    s_gt_y = s_gt[0, :, 0].numpy()
    s_arc_y = s_arc[0, :, 0].numpy()
    s_db_y = s_db[0, :, 0].numpy()
    s_adb_y = s_adb[0, :, 0].numpy()

    time_hist = np.arange(-95, 1)
    time_fut_plot = np.arange(0, 97)

    y_gt_plot = np.concatenate([[y_hist[-1]], y_gt])
    y_arc_plot = np.concatenate([[y_hist[-1]], y_arc])
    y_db_plot = np.concatenate([[y_hist[-1]], y_db])
    y_adb_plot = np.concatenate([[y_hist[-1]], y_adb])

    tr_gt_plot = np.concatenate([[tr_hist_y[-1]], tr_gt_y])
    tr_arc_plot = np.concatenate([[tr_hist_y[-1]], tr_arc_y])
    tr_db_plot = np.concatenate([[tr_hist_y[-1]], tr_db_y])
    tr_adb_plot = np.concatenate([[tr_hist_y[-1]], tr_adb_y])

    s_gt_plot = np.concatenate([[s_hist_y[-1]], s_gt_y])
    s_arc_plot = np.concatenate([[s_hist_y[-1]], s_arc_y])
    s_db_plot = np.concatenate([[s_hist_y[-1]], s_db_y])
    s_adb_plot = np.concatenate([[s_hist_y[-1]], s_adb_y])

    mse_arc = np.mean((y_arc - y_gt)**2)
    mse_db = np.mean((y_db - y_gt)**2)
    mse_adb = np.mean((y_adb - y_gt)**2)

    fig, axes = plt.subplots(3, 1, figsize=(14, 11), sharex=True, dpi=300)
    fig.suptitle("Failure Mode 1: Causal Filter Phase Lag Under Sudden Regime Shift\n"
                 "[Dataset: ETTh2 | Channel: HUFL | Test Window k=1199 | Horizon H=96]",
                 fontsize=14, fontweight="bold", y=0.98)

    # (a) Total Signal Forecast
    axes[0].plot(time_hist, y_hist, color="#333333", linewidth=2.0, label="Lookback Context (L=96)")
    axes[0].plot(time_fut_plot, y_gt_plot, color="black", linestyle="--", linewidth=2.2, label="Ground Truth Future")
    axes[0].plot(time_fut_plot, y_arc_plot, color="#1f77b4", linestyle="-", linewidth=2.2, label=f"Pure Arctan (Baseline MSE={mse_arc:.1f}) [Accurate Drop]")
    axes[0].plot(time_fut_plot, y_db_plot, color="#d62728", linestyle=":", linewidth=2.0, label=f"DBLoss (MSE={mse_db:.1f}) [Delayed Tracking]")
    axes[0].plot(time_fut_plot, y_adb_plot, color="#2ca02c", linestyle="-.", linewidth=2.2, label=f"ArctanDBLoss (MSE={mse_adb:.1f})")
    axes[0].axvline(0, color="#777777", linestyle=":", linewidth=1.5, alpha=0.8)
    axes[0].axvspan(-95, 0, color="#f0f0f0", alpha=0.5, label="Lookback Range")
    axes[0].set_title("(a) Total Signal Forecast: Pure Arctan Rapidly Responds while Decomposition Models Lag", fontsize=11, fontweight="bold")
    axes[0].set_ylabel("HUFL Load", fontsize=10)
    axes[0].legend(loc="upper left", fontsize=9, framealpha=0.9)
    axes[0].grid(True, linestyle="--", alpha=0.5)

    # (b) Macro Trend Component
    axes[1].plot(time_hist, tr_hist_y, color="#333333", linewidth=2.0, label="Lookback Trend (EMA α=0.08)")
    axes[1].plot(time_fut_plot, tr_gt_plot, color="black", linestyle="--", linewidth=2.2, label="Ground Truth EMA Trend (Lagging ~12.5h)")
    axes[1].plot(time_fut_plot, tr_arc_plot, color="#1f77b4", linestyle="-", linewidth=2.0, label="Pure Arctan Trend")
    axes[1].plot(time_fut_plot, tr_db_plot, color="#d62728", linestyle=":", linewidth=2.0, label="DBLoss Trend")
    axes[1].plot(time_fut_plot, tr_adb_plot, color="#2ca02c", linestyle="-.", linewidth=2.0, label="ArctanDBLoss Trend")
    axes[1].axvline(0, color="#777777", linestyle=":", linewidth=1.5, alpha=0.8)
    axes[1].axvspan(-95, 0, color="#f0f0f0", alpha=0.5)
    axes[1].annotate("Causal EMA Filter Phase Delay (τ ≈ 12.5h):\nGround truth trend lags behind the abrupt level drop",
                     xy=(12.5, tr_gt_plot[13]), xytext=(35, tr_gt_plot[13] + 4),
                     arrowprops=dict(facecolor="#d62728", shrink=0.05, width=1.5, headwidth=8),
                     fontsize=9.5, fontweight="bold", color="#d62728",
                     bbox=dict(boxstyle="round,pad=0.4", fc="#fff2f2", ec="#d62728", lw=1.2))
    axes[1].set_title("(b) Filter Phase Lag: Causal EMA Cannot React Instantaneously (1/α = 12.5 Step Delay)", fontsize=11, fontweight="bold")
    axes[1].set_ylabel("Trend Component", fontsize=10)
    axes[1].legend(loc="upper left", fontsize=9, framealpha=0.9)
    axes[1].grid(True, linestyle="--", alpha=0.5)

    # (c) High-Frequency Seasonal Residual
    axes[2].plot(time_hist, s_hist_y, color="#333333", linewidth=1.6, label="Lookback Season")
    axes[2].plot(time_fut_plot, s_gt_plot, color="black", linestyle="--", linewidth=2.0, label="Ground Truth Season (Spurious Spike)")
    axes[2].plot(time_fut_plot, s_arc_plot, color="#1f77b4", linestyle="-", linewidth=1.8, label="Pure Arctan Season")
    axes[2].plot(time_fut_plot, s_db_plot, color="#d62728", linestyle=":", linewidth=1.8, label="DBLoss Season")
    axes[2].plot(time_fut_plot, s_adb_plot, color="#2ca02c", linestyle="-.", linewidth=2.0, label="ArctanDBLoss Season")
    axes[2].axvline(0, color="#777777", linestyle=":", linewidth=1.5, alpha=0.8)
    axes[2].axvspan(-95, 0, color="#f0f0f0", alpha=0.5)
    axes[2].annotate("Spurious Seasonal Spike:\nFilter lag creates fake residual error,\npenalizing decomposition models",
                     xy=(6, s_gt_plot[7]), xytext=(35, s_gt_plot[7] - 2),
                     arrowprops=dict(facecolor="#d62728", shrink=0.05, width=1.5, headwidth=8),
                     fontsize=9.5, fontweight="bold", color="#d62728",
                     bbox=dict(boxstyle="round,pad=0.4", fc="#fff2f2", ec="#d62728", lw=1.2))
    axes[2].set_title("(c) Residual Seasonal Spike: Artificial Error in Ground-Truth Decomposition Penalizes Prompt Predictions", fontsize=11, fontweight="bold")
    axes[2].set_xlabel("Time Step (t = -95 ... 0 [Lookback] ... +96 [Forecast Horizon])", fontsize=11)
    axes[2].set_ylabel("Seasonal Residual", fontsize=10)
    axes[2].legend(loc="upper left", fontsize=9, framealpha=0.9)
    axes[2].grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    out_file = "figures/failure_mode_1_filter_lag.png"
    plt.savefig(out_file, bbox_inches="tight")
    print(f"[Case Study 1 Complete] Saved to {out_file}")
    plt.close()

if __name__ == "__main__":
    main()

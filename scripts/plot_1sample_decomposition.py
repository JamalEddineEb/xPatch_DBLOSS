#!/usr/bin/env python3
"""
Plot 4: 1-Sample Signal & Component Decomposition (Slide 2 / Slide 4 Diagnostic).
Maps to Points 2 & 3 of the project vision: Explaining xPatch internal decomposition + DBLoss in 60 seconds without a wall of equations.

3-Row Stacked Time-Series Plot on ETTh1 (H=96):
- Row 1: Full Signal (Ground Truth in black, Pure Arctan in dashed orange, Tuned ArctanDB in solid blue).
- Row 2: Extracted Trend Component (Y_trend vs Y_hat_trend using the DBLoss EMA filter with α*=0.20).
- Row 3: Extracted Seasonal Component (Y_seasonal vs Y_hat_seasonal).
"""

from pathlib import Path
import sys
import tarfile
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from ts_benchmark.analyze_results.load import _canonical, _decode

OUT_DIR = PROJECT_ROOT / "figures" / "presentation"
OUT_DIR.mkdir(parents=True, exist_ok=True)


class EMA(nn.Module):
    """Exponential Moving Average filter matching xPatch decomposition."""
    def __init__(self, alpha=0.20):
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
        x_d = torch.div(x_d, divisor)
        return x_d.to(torch.float32)


class DECOMP(nn.Module):
    def __init__(self, alpha=0.20):
        super().__init__()
        self.ma = EMA(alpha)

    def forward(self, x):
        trend = self.ma(x)
        season = x - trend
        return season, trend


def load_tar_data(tar_path, h=96):
    with tarfile.open(tar_path, "r:gz") as tar:
        m = [m for m in tar.getmembers() if m.name.endswith(".csv")][0]
        df = pd.read_csv(tar.extractfile(m), usecols=["actual_data", "inference_data"])
    act = _canonical(_decode(df["actual_data"].iloc[0]), h)
    pred = _canonical(_decode(df["inference_data"].iloc[0]), h)
    return act, pred


def plot_1sample_decomposition():
    decomp = DECOMP(alpha=0.20)

    # 1. Load actual ground truth and inference predictions
    p_arc = PROJECT_ROOT / "result/Arctan/ETTh1/xPatch.1793993972.speed-25.encs.concordia.ca.594582.csv.tar.gz"
    p_adb = PROJECT_ROOT / "result/ab/ArctanDBLoss_b0.80/ETTh1/xPatch.1794421302.speed-17.encs.concordia.ca.2480721.csv.tar.gz"

    act_all, pred_arc_all = load_tar_data(p_arc, h=96)
    _, pred_adb_all = load_tar_data(p_adb, h=96)

    # Window k=1782, channel_idx=6 (OT - Oil Temperature)
    k = 1782
    ch_idx = 6
    ch_name = "OT (Oil Temperature)"

    lookback = np.stack([act_all[k - 96 + i, 0, :] for i in range(96)], axis=0)
    gt_fut = act_all[k]
    p_arc = pred_arc_all[k]
    p_adb = pred_adb_all[k]

    # Convert to PyTorch tensors for DECOMP
    t_hist = torch.tensor(lookback[:, ch_idx : ch_idx + 1]).unsqueeze(0)
    t_gt = torch.tensor(gt_fut[:, ch_idx : ch_idx + 1]).unsqueeze(0)
    t_arc = torch.tensor(p_arc[:, ch_idx : ch_idx + 1]).unsqueeze(0)
    t_adb = torch.tensor(p_adb[:, ch_idx : ch_idx + 1]).unsqueeze(0)

    s_hist, tr_hist = decomp(t_hist)
    s_gt, tr_gt = decomp(t_gt)
    s_arc, tr_arc = decomp(t_arc)
    s_adb, tr_adb = decomp(t_adb)

    y_hist = lookback[:, ch_idx]
    y_gt = gt_fut[:, ch_idx]
    y_arc = p_arc[:, ch_idx]
    y_adb = p_adb[:, ch_idx]

    tr_hist = tr_hist[0, :, 0].numpy()
    tr_gt = tr_gt[0, :, 0].numpy()
    tr_arc = tr_arc[0, :, 0].numpy()
    tr_adb = tr_adb[0, :, 0].numpy()

    s_hist = s_hist[0, :, 0].numpy()
    s_gt = s_gt[0, :, 0].numpy()
    s_arc = s_arc[0, :, 0].numpy()
    s_adb = s_adb[0, :, 0].numpy()

    time_hist = np.arange(-95, 1)
    time_fut_plot = np.arange(0, 97)

    y_gt_plot = np.concatenate([[y_hist[-1]], y_gt])
    y_arc_plot = np.concatenate([[y_hist[-1]], y_arc])
    y_adb_plot = np.concatenate([[y_hist[-1]], y_adb])

    tr_gt_plot = np.concatenate([[tr_hist[-1]], tr_gt])
    tr_arc_plot = np.concatenate([[tr_hist[-1]], tr_arc])
    tr_adb_plot = np.concatenate([[tr_hist[-1]], tr_adb])

    s_gt_plot = np.concatenate([[s_hist[-1]], s_gt])
    s_arc_plot = np.concatenate([[s_hist[-1]], s_arc])
    s_adb_plot = np.concatenate([[s_hist[-1]], s_adb])

    mse_arc = np.mean((y_arc - y_gt) ** 2)
    mse_adb = np.mean((y_adb - y_gt) ** 2)
    pct_impr = ((mse_arc - mse_adb) / mse_arc) * 100.0

    tr_mse_arc = np.mean((tr_arc - tr_gt) ** 2)
    tr_mse_adb = np.mean((tr_adb - tr_gt) ** 2)
    tr_pct_impr = ((tr_mse_arc - tr_mse_adb) / tr_mse_arc) * 100.0

    s_mse_arc = np.mean((s_arc - s_gt) ** 2)
    s_mse_adb = np.mean((s_adb - s_gt) ** 2)
    s_pct_impr = ((s_mse_arc - s_mse_adb) / s_mse_arc) * 100.0

    # Create 3-row stacked plot
    fig, axes = plt.subplots(3, 1, figsize=(15, 10), sharex=True, dpi=300)
    fig.patch.set_facecolor("#ffffff")

    # Colors
    c_hist = "#7F8C8D"
    c_gt = "#111111"
    c_arc = "#D35400"      # Dashed orange
    c_adb = "#1B4F72"      # Solid royal blue

    # -------------------------------------------------------------
    # Row 1: Full Composite Signal
    # -------------------------------------------------------------
    ax1 = axes[0]
    ax1.set_facecolor("#FAFAFA")
    ax1.plot(time_hist, y_hist, color=c_hist, linewidth=1.8, label="Historical Lookback (96 steps)")
    ax1.plot(time_fut_plot, y_gt_plot, color=c_gt, linewidth=2.4, label="Ground Truth Future Y")
    ax1.plot(time_fut_plot, y_arc_plot, color=c_arc, linestyle="--", linewidth=2.0, label="Pure Arctan (Baseline)")
    ax1.plot(time_fut_plot, y_adb_plot, color=c_adb, linestyle="-", linewidth=2.4, label="Tuned ArctanDB (Joint Optimum ★)")

    ax1.axvline(0, color="#888888", linestyle=":", linewidth=1.3)
    ax1.axvspan(0, 96, color="#EBF5FB", alpha=0.35)
    ax1.set_title("Row 1: Full Signal Forecast (Ground Truth vs. Pure Arctan vs. Tuned ArctanDB)",
                  fontsize=12, fontweight="bold", loc="left", color="#1B2631")
    ax1.set_ylabel("Signal Amplitude\n[OT Channel]", fontsize=10, fontweight="bold")
    ax1.legend(loc="upper left", fontsize=8.8, frameon=True, facecolor="#FFFFFF")
    ax1.grid(True, linestyle=":", alpha=0.6)

    ax1.text(
        0.985, 0.08,
        f"Overall Signal MSE:\nPure Arctan:  {mse_arc:.4f}\nTuned ArctanDB: {mse_adb:.4f}\nMSE Reduction: {pct_impr:+.1f}% ★",
        transform=ax1.transAxes, ha="right", va="bottom", fontsize=8.8, fontweight="bold", color="#1B4F72",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#EBF5FB", edgecolor="#AED6F1", alpha=0.95),
    )

    # -------------------------------------------------------------
    # Row 2: Extracted Trend Component (EMA alpha*=0.20)
    # -------------------------------------------------------------
    ax2 = axes[1]
    ax2.set_facecolor("#FAFAFA")
    ax2.plot(time_hist, tr_hist, color=c_hist, linewidth=1.8, label="Trend Lookback")
    ax2.plot(time_fut_plot, tr_gt_plot, color=c_gt, linewidth=2.4, label="Ground Truth Trend Y_trend")
    ax2.plot(time_fut_plot, tr_arc_plot, color=c_arc, linestyle="--", linewidth=2.0, label="Pure Arctan Trend")
    ax2.plot(time_fut_plot, tr_adb_plot, color=c_adb, linestyle="-", linewidth=2.4, label="Tuned ArctanDB Trend (α*=0.20)")

    ax2.axvline(0, color="#888888", linestyle=":", linewidth=1.3)
    ax2.axvspan(0, 96, color="#EBF5FB", alpha=0.35)
    ax2.set_title("Row 2: Extracted Trend Component Y_trend via DBLoss EMA Filter (α*=0.20)",
                  fontsize=12, fontweight="bold", loc="left", color="#1B2631")
    ax2.set_ylabel("Trend Amplitude\n[Smooth Drift]", fontsize=10, fontweight="bold")
    ax2.legend(loc="upper left", fontsize=8.8, frameon=True, facecolor="#FFFFFF")
    ax2.grid(True, linestyle=":", alpha=0.6)

    ax2.text(
        0.985, 0.08,
        f"Trend Stream MSE (Weight 1 - β = 0.20):\nPure Arctan:  {tr_mse_arc:.4f}\nTuned ArctanDB: {tr_mse_adb:.4f}\nTrend MSE Reduction: {tr_pct_impr:+.1f}%",
        transform=ax2.transAxes, ha="right", va="bottom", fontsize=8.8, fontweight="bold", color="#1B4F72",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#EBF5FB", edgecolor="#AED6F1", alpha=0.95),
    )

    # -------------------------------------------------------------
    # Row 3: Extracted Seasonal Component
    # -------------------------------------------------------------
    ax3 = axes[2]
    ax3.set_facecolor("#FAFAFA")
    ax3.plot(time_hist, s_hist, color=c_hist, linewidth=1.8, label="Seasonal Lookback")
    ax3.plot(time_fut_plot, s_gt_plot, color=c_gt, linewidth=2.4, label="Ground Truth Seasonal Y_seasonal")
    ax3.plot(time_fut_plot, s_arc_plot, color=c_arc, linestyle="--", linewidth=2.0, label="Pure Arctan Season")
    ax3.plot(time_fut_plot, s_adb_plot, color=c_adb, linestyle="-", linewidth=2.4, label="Tuned ArctanDB Season (β*=0.80)")

    ax3.axvline(0, color="#888888", linestyle=":", linewidth=1.3)
    ax3.axvspan(0, 96, color="#EBF5FB", alpha=0.35)
    ax3.set_title("Row 3: Extracted Seasonal Component Y_seasonal (Oscillations & Harmonics)",
                  fontsize=12, fontweight="bold", loc="left", color="#1B2631")
    ax3.set_ylabel("Seasonal Amplitude\n[Zero-Mean Waves]", fontsize=10, fontweight="bold")
    ax3.set_xlabel("Timesteps (-95 ... 0 [Lookback] ... +96 [Forecast Horizon])", fontsize=10.5, fontweight="bold", labelpad=8)
    ax3.legend(loc="upper left", fontsize=8.8, frameon=True, facecolor="#FFFFFF")
    ax3.grid(True, linestyle=":", alpha=0.6)

    ax3.text(
        0.985, 0.08,
        f"Seasonal Stream MSE (Weight β = 0.80):\nPure Arctan:  {s_mse_arc:.4f}\nTuned ArctanDB: {s_mse_adb:.4f}\nSeasonal MSE Reduction: {s_pct_impr:+.1f}%",
        transform=ax3.transAxes, ha="right", va="bottom", fontsize=8.8, fontweight="bold", color="#1B4F72",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#EBF5FB", edgecolor="#AED6F1", alpha=0.95),
    )

    fig.suptitle(
        f"1-Sample Diagnostic: xPatch Signal & Component Decomposition on ETTh1 (Window k={k}, Channel={ch_name})\n"
        f"Shows How DBLoss Explicitly Supervised the Trend (α*=0.20) and Seasonal (β*=0.80) Streams to Eliminate Phase Lag",
        fontsize=13.5,
        fontweight="bold",
        color="#0E1B2B",
        y=1.02,
    )
    plt.tight_layout()

    for fmt in ["png", "pdf"]:
        out_path = OUT_DIR / f"plot4_1sample_decomposition.{fmt}"
        plt.savefig(out_path, bbox_inches="tight", dpi=300)
        print(f"[Done] Saved: {out_path}")

    # Copy to artifact directory
    artifact_dir = Path("/home/j/j_elbeti/.gemini/antigravity-cli/brain/ff49aa56-369d-4ca3-893f-837c5a15564f")
    if artifact_dir.exists():
        import shutil
        shutil.copy(OUT_DIR / "plot4_1sample_decomposition.png", artifact_dir / "plot4_1sample_decomposition.png")
        print(f"[Done] Copied to artifact directory: {artifact_dir / 'plot4_1sample_decomposition.png'}")
    plt.close()


if __name__ == "__main__":
    plot_1sample_decomposition()

#!/usr/bin/env python3
"""
Publication-Quality Case Study Suite for Decomposition Loss (DBLoss / ArctanDBLoss).
Visualizes specific test windows and channels where Decomposition Loss significantly
outperforms the Pure Arctan baseline.

Outputs:
1. Individual 3-panel decomposed figures (Signal, Trend, Season) for each regime.
2. A unified 2x2 master publication figure comparing all 4 superiority cases side-by-side.
"""

from pathlib import Path
import tarfile
import numpy as np
import sys
import tarfile
from pathlib import Path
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

OUT_DIR = PROJECT_ROOT / "figures" / "case_studies"
OUT_DIR.mkdir(parents=True, exist_ok=True)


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
        x_d = torch.div(x_d, divisor)
        return x_d.to(torch.float32)


class DECOMP(nn.Module):
    def __init__(self, alpha=0.08):
        super().__init__()
        self.ma = EMA(alpha)

    def forward(self, x):
        trend = self.ma(x)
        season = x - trend
        return season, trend


decomp = DECOMP(alpha=0.08)


def load_data(tar_path, h=96):
    with tarfile.open(tar_path, "r:gz") as tar:
        m = [m for m in tar.getmembers() if m.name.endswith(".csv")][0]
        df = pd.read_csv(tar.extractfile(m), usecols=["actual_data", "inference_data"])
    act = _canonical(_decode(df["actual_data"].iloc[0]), h)
    pred = _canonical(_decode(df["inference_data"].iloc[0]), h)
    return act, pred


def extract_window_components(act_all, pred_arc_all, pred_adb_all, k, channel_idx):
    """Reconstructs lookback, ground truth future, and predictions with DECOMP."""
    lookback = np.stack([act_all[k - 96 + i, 0, :] for i in range(96)], axis=0)
    gt_fut = act_all[k]
    p_arc = pred_arc_all[k]
    p_adb = pred_adb_all[k]

    # Convert to PyTorch tensors for DECOMP
    t_hist = torch.tensor(lookback[:, channel_idx : channel_idx + 1]).unsqueeze(0)
    t_gt = torch.tensor(gt_fut[:, channel_idx : channel_idx + 1]).unsqueeze(0)
    t_arc = torch.tensor(p_arc[:, channel_idx : channel_idx + 1]).unsqueeze(0)
    t_adb = torch.tensor(p_adb[:, channel_idx : channel_idx + 1]).unsqueeze(0)

    s_hist, tr_hist = decomp(t_hist)
    s_gt, tr_gt = decomp(t_gt)
    s_arc, tr_arc = decomp(t_arc)
    s_adb, tr_adb = decomp(t_adb)

    return {
        "y_hist": lookback[:, channel_idx],
        "y_gt": gt_fut[:, channel_idx],
        "y_arc": p_arc[:, channel_idx],
        "y_adb": p_adb[:, channel_idx],
        "tr_hist": tr_hist[0, :, 0].numpy(),
        "tr_gt": tr_gt[0, :, 0].numpy(),
        "tr_arc": tr_arc[0, :, 0].numpy(),
        "tr_adb": tr_adb[0, :, 0].numpy(),
        "s_hist": s_hist[0, :, 0].numpy(),
        "s_gt": s_gt[0, :, 0].numpy(),
        "s_arc": s_arc[0, :, 0].numpy(),
        "s_adb": s_adb[0, :, 0].numpy(),
    }


def plot_decomposed_case(case_dict, out_prefix):
    """Plots a 3-panel detailed diagnostic breakdown (Signal, Trend, Season)."""
    fig, axes = plt.subplots(3, 1, figsize=(14, 9.5), sharex=True, dpi=300)
    fig.patch.set_facecolor("#ffffff")

    d = case_dict
    time_hist = np.arange(-95, 1)
    time_fut_plot = np.arange(0, 97)

    y_gt_plot = np.concatenate([[d["y_hist"][-1]], d["y_gt"]])
    y_arc_plot = np.concatenate([[d["y_hist"][-1]], d["y_arc"]])
    y_adb_plot = np.concatenate([[d["y_hist"][-1]], d["y_adb"]])

    tr_gt_plot = np.concatenate([[d["tr_hist"][-1]], d["tr_gt"]])
    tr_arc_plot = np.concatenate([[d["tr_hist"][-1]], d["tr_arc"]])
    tr_adb_plot = np.concatenate([[d["tr_hist"][-1]], d["tr_adb"]])

    s_gt_plot = np.concatenate([[d["s_hist"][-1]], d["s_gt"]])
    s_arc_plot = np.concatenate([[d["s_hist"][-1]], d["s_arc"]])
    s_adb_plot = np.concatenate([[d["s_hist"][-1]], d["s_adb"]])

    mse_arc = np.mean((d["y_arc"] - d["y_gt"]) ** 2)
    mse_adb = np.mean((d["y_adb"] - d["y_gt"]) ** 2)
    pct_impr = ((mse_arc - mse_adb) / mse_arc) * 100.0

    tr_mse_arc = np.mean((d["tr_arc"] - d["tr_gt"]) ** 2)
    tr_mse_adb = np.mean((d["tr_adb"] - d["tr_gt"]) ** 2)

    s_mse_arc = np.mean((d["s_arc"] - d["s_gt"]) ** 2)
    s_mse_adb = np.mean((d["s_adb"] - d["s_gt"]) ** 2)

    # Panel (a): Reconstructed Signal
    ax0 = axes[0]
    ax0.set_facecolor("#FAFAFA")
    ax0.plot(time_hist, d["y_hist"], color="#555555", linewidth=1.5, label="Lookback History (L=96)")
    ax0.plot(time_fut_plot, y_gt_plot, color="#111111", linestyle="--", linewidth=2.0, label="Ground Truth Target")
    ax0.plot(time_fut_plot, y_arc_plot, color="#D32F2F", linestyle="-.", linewidth=1.8, label=f"Pure Arctan Baseline (MSE = {mse_arc:.3f})")
    ax0.plot(time_fut_plot, y_adb_plot, color="#1565C0", linestyle="-", linewidth=2.2, label=f"ArctanDBLoss (MSE = {mse_adb:.3f}, -{pct_impr:.1f}%)")
    ax0.axvline(0, color="#777777", linestyle=":", linewidth=1.2)
    ax0.axvspan(-95, 0, color="#EEEEEE", alpha=0.6)
    ax0.set_title(f"(a) Forecast Trajectory vs. Ground Truth (Error Reduction: -{pct_impr:.1f}%)", fontsize=11, fontweight="bold", loc="left")
    ax0.set_ylabel(d["channel_name"], fontsize=10, fontweight="semibold")
    ax0.legend(loc="upper left", fontsize=8.8, frameon=True, facecolor="#FFFFFF")
    ax0.grid(True, linestyle=":", alpha=0.6)

    # Panel (b): Macro Trend Component
    ax1 = axes[1]
    ax1.set_facecolor("#FAFAFA")
    ax1.plot(time_hist, d["tr_hist"], color="#555555", linewidth=1.5, label="Lookback Trend")
    ax1.plot(time_fut_plot, tr_gt_plot, color="#111111", linestyle="--", linewidth=2.0, label="Ground Truth Trend")
    ax1.plot(time_fut_plot, tr_arc_plot, color="#D32F2F", linestyle="-.", linewidth=1.8, label=f"Pure Arctan Trend (MSE = {tr_mse_arc:.3f})")
    ax1.plot(time_fut_plot, tr_adb_plot, color="#1565C0", linestyle="-", linewidth=2.2, label=f"ArctanDBLoss Trend (MSE = {tr_mse_adb:.3f})")
    ax1.axvline(0, color="#777777", linestyle=":", linewidth=1.2)
    ax1.axvspan(-95, 0, color="#EEEEEE", alpha=0.6)
    ax1.set_title("(b) Macro Trend Component (Causal Low-Pass EMA Decomposition)", fontsize=11, fontweight="bold", loc="left")
    ax1.set_ylabel("Trend Value", fontsize=10, fontweight="semibold")
    ax1.legend(loc="upper left", fontsize=8.8, frameon=True, facecolor="#FFFFFF")
    ax1.grid(True, linestyle=":", alpha=0.6)

    # Panel (c): Seasonal Component
    ax2 = axes[2]
    ax2.set_facecolor("#FAFAFA")
    ax2.plot(time_hist, d["s_hist"], color="#555555", linewidth=1.5, label="Lookback Season")
    ax2.plot(time_fut_plot, s_gt_plot, color="#111111", linestyle="--", linewidth=2.0, label="Ground Truth Season")
    ax2.plot(time_fut_plot, s_arc_plot, color="#D32F2F", linestyle="-.", linewidth=1.8, label=f"Pure Arctan Season (MSE = {s_mse_arc:.3f})")
    ax2.plot(time_fut_plot, s_adb_plot, color="#1565C0", linestyle="-", linewidth=2.2, label=f"ArctanDBLoss Season (MSE = {s_mse_adb:.3f})")
    ax2.axvline(0, color="#777777", linestyle=":", linewidth=1.2)
    ax2.axvspan(-95, 0, color="#EEEEEE", alpha=0.6)
    ax2.set_title("(c) Seasonal Harmonic Component (Zero-Mean Residual Cycle)", fontsize=11, fontweight="bold", loc="left")
    ax2.set_xlabel("Normalized Timesteps: -95 ... 0 [Lookback Horizon] ... +96 [Forecast Rollout]", fontsize=10.5, fontweight="semibold")
    ax2.set_ylabel("Seasonal Value", fontsize=10, fontweight="semibold")
    ax2.legend(loc="upper left", fontsize=8.8, frameon=True, facecolor="#FFFFFF")
    ax2.grid(True, linestyle=":", alpha=0.6)

    fig.suptitle(
        f"Case Study: {d['title']}\n[Dataset: {d['dataset']}, Channel: {d['channel_name']}, Window k={d['k']}]",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
        color="#111111",
    )
    plt.tight_layout()

    for fmt in ["png", "pdf"]:
        out_file = OUT_DIR / f"{out_prefix}.{fmt}"
        plt.savefig(out_file, bbox_inches="tight", dpi=300)
    print(f"[Done] Saved decomposed case study: {OUT_DIR / f'{out_prefix}.png'}")
    plt.close()


def plot_master_2x2_comparison(cases_data):
    """
    Consolidates 4 distinct superiority cases into a high-contrast 2x2 grid.
    Visualizes the raw forecast trajectories vs. Ground Truth with shaded lookbacks and exact errors.
    """
    fig, axes = plt.subplots(2, 2, figsize=(18, 11), dpi=300)
    fig.patch.set_facecolor("#ffffff")

    time_hist = np.arange(-95, 1)
    time_fut_plot = np.arange(0, 97)

    for idx, d in enumerate(cases_data):
        ax = axes[idx // 2, idx % 2]
        ax.set_facecolor("#FAFAFA")

        y_gt_plot = np.concatenate([[d["y_hist"][-1]], d["y_gt"]])
        y_arc_plot = np.concatenate([[d["y_hist"][-1]], d["y_arc"]])
        y_adb_plot = np.concatenate([[d["y_hist"][-1]], d["y_adb"]])

        mse_arc = np.mean((d["y_arc"] - d["y_gt"]) ** 2)
        mse_adb = np.mean((d["y_adb"] - d["y_gt"]) ** 2)
        pct_impr = ((mse_arc - mse_adb) / mse_arc) * 100.0

        # Plot Lookback and Trajectories
        ax.plot(time_hist, d["y_hist"], color="#555555", linewidth=1.6, label="Lookback History (L=96)")
        ax.plot(time_fut_plot, y_gt_plot, color="#111111", linestyle="--", linewidth=2.2, label="Ground Truth Target")
        ax.plot(time_fut_plot, y_arc_plot, color="#D32F2F", linestyle="-.", linewidth=2.0, label=f"Pure Arctan Baseline (MSE: {mse_arc:.3f})")
        ax.plot(time_fut_plot, y_adb_plot, color="#1565C0", linestyle="-", linewidth=2.4, label=f"ArctanDBLoss (MSE: {mse_adb:.3f}, -{pct_impr:.1f}%)")

        ax.axvline(0, color="#777777", linestyle=":", linewidth=1.3)
        ax.axvspan(-95, 0, color="#EEEEEE", alpha=0.6)

        # Highlight callout box
        box_text = f"Error Reduction: -{pct_impr:.1f}%\nMSE: {mse_arc:.3f} → {mse_adb:.3f}"
        ax.text(
            0.97, 0.05, box_text,
            transform=ax.transAxes,
            fontsize=9.5,
            fontweight="bold",
            color="#0D47A1",
            ha="right",
            va="bottom",
            bbox=dict(boxstyle="round,pad=0.5", facecolor="#E3F2FD", edgecolor="#90CAF9", alpha=0.9),
        )

        ax.set_title(
            f"Case {idx + 1}: {d['title']}\n[{d['dataset']} | {d['channel_name']} | Window k={d['k']}]",
            fontsize=11.5,
            fontweight="bold",
            loc="left",
            pad=10,
            color="#212121",
        )
        ax.set_ylabel(d["channel_name"], fontsize=10, fontweight="semibold")
        ax.set_xlabel("Timesteps (-95 ... 0 [Lookback] ... +96 [Forecast])", fontsize=9.5, fontweight="semibold")
        ax.legend(loc="upper left", fontsize=8.5, frameon=True, facecolor="#FFFFFF")
        ax.grid(True, linestyle=":", alpha=0.6)

    fig.suptitle(
        "Empirical Case Studies: Significant Forecast Accuracy Gains of ArctanDBLoss vs. Pure Arctan Baseline",
        fontsize=14,
        fontweight="bold",
        color="#111111",
        y=0.99,
    )
    plt.tight_layout()

    for fmt in ["png", "pdf"]:
        out_file = OUT_DIR / f"master_forecast_superiority_cases.{fmt}"
        plt.savefig(out_file, bbox_inches="tight", dpi=300)

    print(f"[Done] Saved master 2x2 comparison figure: {OUT_DIR / 'master_forecast_superiority_cases.png'}")
    plt.close()


def main():
    print("=" * 80)
    print("=== Extracting Case Studies Where DBLoss Significantly Outperforms ===")
    print("=" * 80)

    # 1. Load Datasets
    p_etth2_arc = PROJECT_ROOT / "result/Arctan/ETTh2/xPatch.1793994273.speed-25.encs.concordia.ca.597126.csv.tar.gz"
    p_etth2_adb = PROJECT_ROOT / "result/ab/ArctanDBLoss_b0.80/ETTh2/xPatch.1794421819.speed-17.encs.concordia.ca.2483846.csv.tar.gz"
    act_etth2, pred_etth2_arc = load_data(p_etth2_arc)
    _, pred_etth2_adb = load_data(p_etth2_adb)

    p_ettm2_arc = PROJECT_ROOT / "result/Arctan/ETTm2/xPatch.1793996071.speed-25.encs.concordia.ca.608209.csv.tar.gz"
    p_ettm2_adb = PROJECT_ROOT / "result/ab/ArctanDBLoss_b0.80/ETTm2/xPatch.1794423083.speed-25.encs.concordia.ca.3634043.csv.tar.gz"
    act_ettm2, pred_ettm2_arc = load_data(p_ettm2_arc)
    _, pred_ettm2_adb = load_data(p_ettm2_adb)

    p_etth1_arc = PROJECT_ROOT / "result/Arctan/ETTh1/xPatch.1793993972.speed-25.encs.concordia.ca.594582.csv.tar.gz"
    p_etth1_adb = PROJECT_ROOT / "result/ab/ArctanDBLoss_b0.80/ETTh1/xPatch.1794421302.speed-17.encs.concordia.ca.2480721.csv.tar.gz"
    act_etth1, pred_etth1_arc = load_data(p_etth1_arc)
    _, pred_etth1_adb = load_data(p_etth1_adb)

    # Define 4 High-Impact Cases
    cases = [
        {
            "dataset": "ETTm2 (15-min)",
            "channel_name": "HULL (High Useless Load)",
            "channel_idx": 1,
            "k": 10430,
            "title": "High-Frequency Harmonic Tracking (Phase & Amplitude Fidelity)",
            "out_prefix": "case_study_1_ettm2_harmonic_tracking",
            "data": extract_window_components(act_ettm2, pred_ettm2_arc, pred_ettm2_adb, 10430, 1),
        },
        {
            "dataset": "ETTh2 (Hourly)",
            "channel_name": "LUFL (Low Useful Load)",
            "channel_idx": 4,
            "k": 2135,
            "title": "Steep Macro Downward Trend with Overlying Seasonality",
            "out_prefix": "case_study_2_etth2_downward_trend",
            "data": extract_window_components(act_etth2, pred_etth2_arc, pred_etth2_adb, 2135, 4),
        },
        {
            "dataset": "ETTh1 (Hourly)",
            "channel_name": "OT (Oil Temperature)",
            "channel_idx": 6,
            "k": 1782,
            "title": "Wide Cyclic Amplitude & Peak-Valley Envelope Tracking",
            "out_prefix": "case_study_3_etth1_amplitude_tracking",
            "data": extract_window_components(act_etth1, pred_etth1_arc, pred_etth1_adb, 1782, 6),
        },
        {
            "dataset": "ETTh2 (Hourly)",
            "channel_name": "HULL (High Useless Load)",
            "channel_idx": 1,
            "k": 528,
            "title": "Rapid Post-Inflection Oscillation Recovery",
            "out_prefix": "case_study_4_etth2_inflection_recovery",
            "data": extract_window_components(act_etth2, pred_etth2_arc, pred_etth2_adb, 528, 1),
        },
    ]

    # Generate individual detailed 3-panel figures
    for c in cases:
        cd = c["data"]
        cd["dataset"] = c["dataset"]
        cd["channel_name"] = c["channel_name"]
        cd["k"] = c["k"]
        cd["title"] = c["title"]
        plot_decomposed_case(cd, c["out_prefix"])

    # Generate master 2x2 publication comparison
    cases_payload = []
    for c in cases:
        cd = c["data"]
        cd["dataset"] = c["dataset"]
        cd["channel_name"] = c["channel_name"]
        cd["k"] = c["k"]
        cd["title"] = c["title"]
        cases_payload.append(cd)

    plot_master_2x2_comparison(cases_payload)
    print("\n[Complete] All case study visualizations generated successfully!")


if __name__ == "__main__":
    main()

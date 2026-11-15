#!/usr/bin/env python3
"""
Publication-Quality Case Study Visualizations.
Compares Pure Arctan, DBLoss (b0.80), and ArctanDBLoss (b0.80) across 3 distinct regimes:
1. Sharp transition regime: Pure Arctan outperforms.
2. High-amplitude periodic regime: ArctanDBLoss outperforms.
3. Transient wave regime: DBLoss outperforms.
All titles, legends, and axis labels are strictly neutral, objective, and professional.
"""

import os
import tarfile
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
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


decomp = DECOMP(0.08)


def load_data(tar_path, h=96):
    with tarfile.open(tar_path, "r:gz") as tar:
        m = [m for m in tar.getmembers() if m.name.endswith(".csv")][0]
        df = pd.read_csv(tar.extractfile(m), usecols=["actual_data", "inference_data"])
    act = _canonical(_decode(df["actual_data"].iloc[0]), h)
    pred = _canonical(_decode(df["inference_data"].iloc[0]), h)
    return act, pred


def plot_single_case(act_arc, pred_arc, pred_db, pred_adb, k, channel_idx, channel_name, figure_title, out_path):
    lookback = np.stack([act_arc[k - 96 + i, 0, :] for i in range(96)], axis=0)
    gt_fut = act_arc[k]
    p_arc = pred_arc[k]
    p_db = pred_db[k]
    p_adb = pred_adb[k]

    # Convert to tensor for DECOMP
    t_hist = torch.tensor(lookback[:, channel_idx : channel_idx + 1]).unsqueeze(0)
    t_gt = torch.tensor(gt_fut[:, channel_idx : channel_idx + 1]).unsqueeze(0)
    t_arc = torch.tensor(p_arc[:, channel_idx : channel_idx + 1]).unsqueeze(0)
    t_db = torch.tensor(p_db[:, channel_idx : channel_idx + 1]).unsqueeze(0)
    t_adb = torch.tensor(p_adb[:, channel_idx : channel_idx + 1]).unsqueeze(0)

    s_hist, tr_hist = decomp(t_hist)
    s_gt, tr_gt = decomp(t_gt)
    s_arc, tr_arc = decomp(t_arc)
    s_db, tr_db = decomp(t_db)
    s_adb, tr_adb = decomp(t_adb)

    # 1D series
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

    # Time indices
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

    # Component Errors
    mse_arc = np.mean((y_arc - y_gt) ** 2)
    mse_db = np.mean((y_db - y_gt) ** 2)
    mse_adb = np.mean((y_adb - y_gt) ** 2)

    tr_mse_arc = np.mean((tr_arc_y - tr_gt_y) ** 2)
    tr_mse_db = np.mean((tr_db_y - tr_gt_y) ** 2)
    tr_mse_adb = np.mean((tr_adb_y - tr_gt_y) ** 2)

    s_mse_arc = np.mean((s_arc_y - s_gt_y) ** 2)
    s_mse_db = np.mean((s_db_y - s_gt_y) ** 2)
    s_mse_adb = np.mean((s_adb_y - s_gt_y) ** 2)

    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    fig, axes = plt.subplots(3, 1, figsize=(13, 9), sharex=True, dpi=300)
    fig.suptitle(f"{figure_title}\n[Dataset: ETTh2, Channel: {channel_name}, Window k={k}]", fontsize=12, fontweight="bold", y=0.98)

    # (a) Total Reconstructed Signal
    axes[0].plot(time_hist, y_hist, color="#444444", linewidth=1.5, label="Lookback (History, L=96)")
    axes[0].plot(time_fut_plot, y_gt_plot, color="#111111", linestyle="--", linewidth=2.0, label="Ground Truth")
    axes[0].plot(time_fut_plot, y_arc_plot, color="#0072B2", linestyle="-", linewidth=1.8, label=f"Pure Arctan (MSE = {mse_arc:.2f})")
    axes[0].plot(time_fut_plot, y_db_plot, color="#D55E00", linestyle=":", linewidth=1.8, label=f"DBLoss β=0.80 (MSE = {mse_db:.2f})")
    axes[0].plot(time_fut_plot, y_adb_plot, color="#009E73", linestyle="-.", linewidth=2.0, label=f"ArctanDBLoss β=0.80 (MSE = {mse_adb:.2f})")
    axes[0].axvline(0, color="#888888", linestyle=":", linewidth=1.2)
    axes[0].axvspan(-95, 0, color="#f0f0f0", alpha=0.5)
    axes[0].set_title("(a) Reconstructed Forecast vs. Ground Truth", fontsize=11, fontweight="bold", loc="left")
    axes[0].set_ylabel(channel_name, fontsize=10)
    axes[0].legend(loc="upper left", fontsize=8.5, frameon=True)
    axes[0].grid(True, linestyle="--", alpha=0.5)

    # (b) Macro Trend Component
    axes[1].plot(time_hist, tr_hist_y, color="#444444", linewidth=1.5, label="Lookback Trend")
    axes[1].plot(time_fut_plot, tr_gt_plot, color="#111111", linestyle="--", linewidth=2.0, label="Ground Truth Trend")
    axes[1].plot(time_fut_plot, tr_arc_plot, color="#0072B2", linestyle="-", linewidth=1.8, label=f"Pure Arctan Trend (MSE = {tr_mse_arc:.2f})")
    axes[1].plot(time_fut_plot, tr_db_plot, color="#D55E00", linestyle=":", linewidth=1.8, label=f"DBLoss Trend (MSE = {tr_mse_db:.2f})")
    axes[1].plot(time_fut_plot, tr_adb_plot, color="#009E73", linestyle="-.", linewidth=2.0, label=f"ArctanDBLoss Trend (MSE = {tr_mse_adb:.2f})")
    axes[1].axvline(0, color="#888888", linestyle=":", linewidth=1.2)
    axes[1].axvspan(-95, 0, color="#f0f0f0", alpha=0.5)
    axes[1].set_title("(b) Macro Trend Component (Causal EMA)", fontsize=11, fontweight="bold", loc="left")
    axes[1].set_ylabel("Trend Value", fontsize=10)
    axes[1].legend(loc="upper left", fontsize=8.5, frameon=True)
    axes[1].grid(True, linestyle="--", alpha=0.5)

    # (c) High-Frequency Seasonal Component
    axes[2].plot(time_hist, s_hist_y, color="#444444", linewidth=1.5, label="Lookback Season")
    axes[2].plot(time_fut_plot, s_gt_plot, color="#111111", linestyle="--", linewidth=2.0, label="Ground Truth Season")
    axes[2].plot(time_fut_plot, s_arc_plot, color="#0072B2", linestyle="-", linewidth=1.8, label=f"Pure Arctan Season (MSE = {s_mse_arc:.2f})")
    axes[2].plot(time_fut_plot, s_db_plot, color="#D55E00", linestyle=":", linewidth=1.8, label=f"DBLoss Season (MSE = {s_mse_db:.2f})")
    axes[2].plot(time_fut_plot, s_adb_plot, color="#009E73", linestyle="-.", linewidth=2.0, label=f"ArctanDBLoss Season (MSE = {s_mse_adb:.2f})")
    axes[2].axvline(0, color="#888888", linestyle=":", linewidth=1.2)
    axes[2].axvspan(-95, 0, color="#f0f0f0", alpha=0.5)
    axes[2].set_title("(c) Seasonal Component (Residual Cycle)", fontsize=11, fontweight="bold", loc="left")
    axes[2].set_xlabel("Time Index (Steps: -95 ... 0 [Lookback] ... +96 [Forecast])", fontsize=10)
    axes[2].set_ylabel("Seasonal Value", fontsize=10)
    axes[2].legend(loc="upper left", fontsize=8.5, frameon=True)
    axes[2].grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"Saved: {out_path}")


def main():
    p_arc = "result/Arctan/ETTh2/xPatch.1793994273.speed-25.encs.concordia.ca.597126.csv.tar.gz"
    p_db = "result/ab/DBLoss_b0.80/ETTh2/xPatch.1794421891.speed-17.encs.concordia.ca.2484211.csv.tar.gz"
    p_adb = "result/ab/ArctanDBLoss_b0.80/ETTh2/xPatch.1794421819.speed-17.encs.concordia.ca.2483846.csv.tar.gz"

    act_arc, pred_arc = load_data(p_arc)
    act_db, pred_db = load_data(p_db)
    act_adb, pred_adb = load_data(p_adb)

    out_dir = Path("figures")
    out_dir.mkdir(exist_ok=True)

    # 1. Case A: Pure Arctan meaningfully outperforms (Window 1218, MUFL)
    plot_single_case(
        act_arc, pred_arc, pred_db, pred_adb,
        k=1218, channel_idx=2, channel_name="MUFL (Medium Useful Load)",
        figure_title="Case Study 1: Step Transition Regime (Pure Arctan Outperforms)",
        out_path=out_dir / "case_study_pure_arctan_wins.png"
    )

    # 2. Case B: ArctanDBLoss (b0.80) meaningfully outperforms (Window 2527, HUFL)
    plot_single_case(
        act_arc, pred_arc, pred_db, pred_adb,
        k=2527, channel_idx=0, channel_name="HUFL (High Useful Load)",
        figure_title="Case Study 2: Periodic Regime (ArctanDBLoss β=0.80 Outperforms)",
        out_path=out_dir / "case_study_arctandb_wins.png"
    )

    # 3. Case C: DBLoss (b0.80) meaningfully outperforms (Window 1130, HUFL)
    plot_single_case(
        act_arc, pred_arc, pred_db, pred_adb,
        k=1130, channel_idx=0, channel_name="HUFL (High Useful Load)",
        figure_title="Case Study 3: Transient Wave Regime (DBLoss β=0.80 Outperforms)",
        out_path=out_dir / "case_study_dbloss_wins.png"
    )

    # Also copy to brain artifact directory
    art_dir = Path("/home/j/j_elbeti/.gemini/antigravity-cli/brain/0c5d8bce-bf6c-4ce8-9792-754d9811d85d")
    import shutil
    for fname in ["case_study_pure_arctan_wins.png", "case_study_arctandb_wins.png", "case_study_dbloss_wins.png"]:
        shutil.copy(out_dir / fname, art_dir / fname)
        print(f"Copied to artifact dir: {fname}")


if __name__ == "__main__":
    main()

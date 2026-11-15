#!/usr/bin/env python3
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import tarfile
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shutil
from pathlib import Path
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

def load_pred_actual(path, h=96):
    with tarfile.open(path, "r:gz") as tar:
        m = [m for m in tar.getmembers() if m.name.endswith(".csv")][0]
        df = pd.read_csv(tar.extractfile(m), usecols=["actual_data", "inference_data"])
    actual = _canonical(_decode(df["actual_data"].iloc[0]), h)
    pred = _canonical(_decode(df["inference_data"].iloc[0]), h)
    return actual, pred

def plot_case(act_arc, pred_arc, pred_db, pred_adb, k, channel_idx, channel_name, case_title, filename):
    lookback = np.stack([act_arc[k - 96 + i, 0, :] for i in range(96)], axis=0)
    gt_fut = act_arc[k]
    p_arc = pred_arc[k]
    p_db = pred_db[k]
    p_adb = pred_adb[k]

    # Convert to tensor for DECOMP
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

    # Smooth boundary at t=0
    time_hist = np.arange(-95, 1) # -95 to 0 (96 points)
    time_fut_plot = np.arange(0, 97) # 0 to 96 (97 points)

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

    # Errors
    mse_arc = np.mean((y_arc - y_gt)**2)
    mse_db = np.mean((y_db - y_gt)**2)
    mse_adb = np.mean((y_adb - y_gt)**2)

    tr_mse_arc = np.mean((tr_arc_y - tr_gt_y)**2)
    tr_mse_db = np.mean((tr_db_y - tr_gt_y)**2)
    tr_mse_adb = np.mean((tr_adb_y - tr_gt_y)**2)

    s_mse_arc = np.mean((s_arc_y - s_gt_y)**2)
    s_mse_db = np.mean((s_db_y - s_gt_y)**2)
    s_mse_adb = np.mean((s_adb_y - s_gt_y)**2)

    fig, axes = plt.subplots(3, 1, figsize=(14, 10.5), sharex=True, dpi=300)
    fig.suptitle(f"{case_title}\n[Dataset: ETTh2 | Channel: {channel_name} | Test Window k={k}]", fontsize=13, fontweight="bold", y=0.98)

    # (a) Total Signal
    axes[0].plot(time_hist, y_hist, color="#2b2b2b", linewidth=1.8, label="Lookback (Input Context, L=96)")
    axes[0].plot(time_fut_plot, y_gt_plot, color="black", linestyle="--", linewidth=2.2, label="Ground Truth Future")
    axes[0].plot(time_fut_plot, y_arc_plot, color="#1f77b4", linestyle="-", linewidth=1.8, label=f"Pure Arctan (Total MSE={mse_arc:.2f})")
    axes[0].plot(time_fut_plot, y_db_plot, color="#d62728", linestyle=":", linewidth=1.8, label=f"Orig DBLoss β=0.80 (Total MSE={mse_db:.2f})")
    axes[0].plot(time_fut_plot, y_adb_plot, color="#2ca02c", linestyle="-.", linewidth=2.2, label=f"ArctanDB β=0.90 (Total MSE={mse_adb:.2f})")
    axes[0].axvline(0, color="#777777", linestyle=":", linewidth=1.5, alpha=0.8)
    axes[0].axvspan(-95, 0, color="#f5f5f5", alpha=0.5, label="Lookback Range")
    axes[0].set_title(f"(a) Total Signal Forecast vs. Ground Truth", fontsize=11, fontweight="bold")
    axes[0].set_ylabel(channel_name, fontsize=10)
    axes[0].legend(loc="upper left", fontsize=8.5, framealpha=0.9)
    axes[0].grid(True, linestyle="--", alpha=0.5)

    # (b) Trend Component
    axes[1].plot(time_hist, tr_hist_y, color="#2b2b2b", linewidth=1.8, label="Lookback Trend")
    axes[1].plot(time_fut_plot, tr_gt_plot, color="black", linestyle="--", linewidth=2.2, label="Ground Truth Trend")
    axes[1].plot(time_fut_plot, tr_arc_plot, color="#1f77b4", linestyle="-", linewidth=1.8, label=f"Pure Arctan Trend (MSE={tr_mse_arc:.2f})")
    axes[1].plot(time_fut_plot, tr_db_plot, color="#d62728", linestyle=":", linewidth=1.8, label=f"Orig DBLoss β=0.80 Trend (MSE={tr_mse_db:.2f})")
    axes[1].plot(time_fut_plot, tr_adb_plot, color="#2ca02c", linestyle="-.", linewidth=2.2, label=f"ArctanDB β=0.90 Trend (MSE={tr_mse_adb:.2f})")
    axes[1].axvline(0, color="#777777", linestyle=":", linewidth=1.5, alpha=0.8)
    axes[1].axvspan(-95, 0, color="#f5f5f5", alpha=0.5)
    axes[1].set_title(f"(b) Macro Trend Component (EMA Filtered)", fontsize=11, fontweight="bold")
    axes[1].set_ylabel("Trend Level", fontsize=10)
    axes[1].legend(loc="upper left", fontsize=8.5, framealpha=0.9)
    axes[1].grid(True, linestyle="--", alpha=0.5)

    # (c) Seasonal Component
    axes[2].plot(time_hist, s_hist_y, color="#2b2b2b", linewidth=1.4, label="Lookback Season")
    axes[2].plot(time_fut_plot, s_gt_plot, color="black", linestyle="--", linewidth=1.8, label="Ground Truth Season")
    axes[2].plot(time_fut_plot, s_arc_plot, color="#1f77b4", linestyle="-", linewidth=1.5, label=f"Pure Arctan Season (MSE={s_mse_arc:.2f})")
    axes[2].plot(time_fut_plot, s_db_plot, color="#d62728", linestyle=":", linewidth=1.5, label=f"Orig DBLoss β=0.80 Season (MSE={s_mse_db:.2f})")
    axes[2].plot(time_fut_plot, s_adb_plot, color="#2ca02c", linestyle="-.", linewidth=2.0, label=f"ArctanDB β=0.90 Season (MSE={s_mse_adb:.2f})")
    axes[2].axvline(0, color="#777777", linestyle=":", linewidth=1.5, alpha=0.8)
    axes[2].axvspan(-95, 0, color="#f5f5f5", alpha=0.5)
    axes[2].set_title(f"(c) High-Frequency Seasonal Component (Residual Cycle)", fontsize=11, fontweight="bold")
    axes[2].set_xlabel("Time Index (t = -95 ... 0 [Lookback Context] ... +96 [Forecast Horizon])", fontsize=10)
    axes[2].set_ylabel("Seasonality", fontsize=10)
    axes[2].legend(loc="upper left", fontsize=8.5, framealpha=0.9)
    axes[2].grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(filename, bbox_inches="tight")
    print(f"Saved {filename}")
    plt.close()

def main():
    path_arc = "result/Arctan/ETTh2/xPatch.1793994273.speed-25.encs.concordia.ca.597126.csv.tar.gz"
    path_db = "result/ab/DBLoss_b0.80/ETTh2/xPatch.1794421891.speed-17.encs.concordia.ca.2484211.csv.tar.gz"
    path_adb = "result/ab/ArctanDBLoss_b0.90/ETTh2/xPatch.1794421956.speed-17.encs.concordia.ca.2484579.csv.tar.gz"

    act_arc, pred_arc = load_pred_actual(path_arc)
    act_db, pred_db = load_pred_actual(path_db)
    act_adb, pred_adb = load_pred_actual(path_adb)

    # 1. HUFL (High Useful Load) - Window 2509 (ArctanDB Dominates)
    plot_case(act_arc, pred_arc, pred_db, pred_adb, 2509, 0, "HUFL (High Useful Load)",
              "Case 1A: ArctanDB Outperforms Pure Arctan (Periodic Regime & Sharp Trajectory Alignment)",
              "figures/case_study_hufl_win2509_adb_beats_arc.png")

    # 2. HUFL (High Useful Load) - Window 1199 (Pure Arctan Dominates)
    plot_case(act_arc, pred_arc, pred_db, pred_adb, 1199, 0, "HUFL (High Useful Load)",
              "Case 2A: Pure Arctan Outperforms ArctanDB (Sudden Level Shift & EMA Phase Distortion)",
              "figures/case_study_hufl_win1199_arc_beats_adb.png")

    # 3. OT (Oil Temperature) - Window 2509
    plot_case(act_arc, pred_arc, pred_db, pred_adb, 2509, 6, "OT (Oil Temperature)",
              "Case 1B: OT Channel Trajectory (Window 2509)",
              "figures/case_study_ot_win2509_adb_beats_arc.png")

    # 4. OT (Oil Temperature) - Window 1199
    plot_case(act_arc, pred_arc, pred_db, pred_adb, 1199, 6, "OT (Oil Temperature)",
              "Case 2B: OT Channel Trajectory (Window 1199)",
              "figures/case_study_ot_win1199_arc_beats_adb.png")

    # Copy to artifact directory
    art_dir = Path("/home/j/j_elbeti/.gemini/antigravity-cli/brain/1a5a7a57-aaf0-45f4-9f87-a0c3cea963a5")
    for f in ["case_study_hufl_win2509_adb_beats_arc.png", "case_study_hufl_win1199_arc_beats_adb.png",
              "case_study_ot_win2509_adb_beats_arc.png", "case_study_ot_win1199_arc_beats_adb.png"]:
        shutil.copy(f"figures/{f}", art_dir / f)
        print(f"Copied to artifact dir: {f}")

if __name__ == "__main__":
    main()

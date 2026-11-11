#!/usr/bin/env python3
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import tarfile
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from ts_benchmark.analyze_results.load import _canonical, _decode

class EMA(nn.Module):
    def __init__(self, alpha):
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
    def __init__(self, alpha):
        super().__init__()
        self.ma = EMA(alpha)

    def forward(self, x):
        trend = self.ma(x)
        return x - trend, trend

def main():
    path_arc = "result/Arctan/ETTh2/xPatch.1793994273.speed-25.encs.concordia.ca.597126.csv.tar.gz"
    with tarfile.open(path_arc, "r:gz") as tar:
        m = [m for m in tar.getmembers() if m.name.endswith(".csv")][0]
        df = pd.read_csv(tar.extractfile(m), usecols=["actual_data"])
    actual = _canonical(_decode(df["actual_data"].iloc[0]), 96)

    # Reconstruct a continuous 192-step segment (lookback + forecast)
    k = 2509
    lookback = np.stack([actual[k - 96 + i, 0, 6] for i in range(96)], axis=0) # OT channel
    fut = actual[k, :, 6]
    signal = np.concatenate([lookback, fut]) # 192 steps

    t_signal = torch.tensor(signal, dtype=torch.float32).view(1, -1, 1)

    alphas = [0.02, 0.08, 0.20, 0.50]
    fig, axes = plt.subplots(len(alphas), 2, figsize=(14, 10.5), sharex=True, dpi=300)
    fig.suptitle("Impact of EMA Smoothing Factor alpha on Signal Decomposition (ETTh2, OT Channel)", fontsize=13, fontweight="bold")

    t_steps = np.arange(-95, 97)

    for i, a in enumerate(alphas):
        decomp = DECOMP(a)
        s, tr = decomp(t_signal)
        tr_np = tr.squeeze().numpy()
        s_np = s.squeeze().numpy()

        w_eff = int(round(2.0 / a - 1.0))
        tau = 1.0 / a

        # (a) Trend vs Raw
        axes[i, 0].plot(t_steps, signal, color="#888888", linewidth=1.2, alpha=0.7, label="Original Signal Y")
        axes[i, 0].plot(t_steps, tr_np, color="#1f77b4", linewidth=2.2, label=f"Trend T_t (alpha={a})")
        axes[i, 0].axvline(0, color="gray", linestyle=":", alpha=0.7)
        axes[i, 0].set_ylabel(f"alpha = {a}\n(W={w_eff}h, lag={tau:.1f}h)", fontsize=10, fontweight="bold")
        axes[i, 0].grid(True, linestyle="--", alpha=0.5)
        axes[i, 0].legend(loc="upper left", fontsize=8.5)
        if i == 0:
            axes[i, 0].set_title("Extracted Macro Trend T_t vs Raw Signal", fontsize=11, fontweight="bold")

        # (b) Seasonality
        axes[i, 1].plot(t_steps, s_np, color="#2ca02c", linewidth=1.5, label=f"Seasonality S_t (alpha={a})")
        axes[i, 1].axhline(0, color="gray", linestyle=":", alpha=0.6)
        axes[i, 1].axvline(0, color="gray", linestyle=":", alpha=0.7)
        axes[i, 1].grid(True, linestyle="--", alpha=0.5)
        axes[i, 1].legend(loc="upper left", fontsize=8.5)
        if i == 0:
            axes[i, 1].set_title("Extracted Seasonal Residual S_t = Y_t - T_t", fontsize=11, fontweight="bold")

    axes[-1, 0].set_xlabel("Time Index (t = -95...0 [Lookback] ... +96 [Forecast])", fontsize=10)
    axes[-1, 1].set_xlabel("Time Index (t = -95...0 [Lookback] ... +96 [Forecast])", fontsize=10)

    plt.tight_layout()
    out_file = "figures/alpha_decomposition_spectrum.png"
    plt.savefig(out_file, bbox_inches="tight")
    print(f"Saved {out_file}")

if __name__ == "__main__":
    main()

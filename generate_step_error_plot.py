import numpy as np
import torch
import torch.nn as nn
import pandas as pd
import tarfile
import glob
import matplotlib.pyplot as plt
from ts_benchmark.analyze_results.load import _canonical, _decode

class EMA(nn.Module):
    def __init__(self, alpha):
        super(EMA, self).__init__()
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
        super(DECOMP, self).__init__()
        self.ma = EMA(alpha)

    def forward(self, x):
        trend = self.ma(x)
        season = x - trend
        return season, trend

decomp = DECOMP(0.08)

def load_data(tar_path, h=96):
    with tarfile.open(tar_path, "r:gz") as tar:
        member = [m for m in tar.getmembers() if m.isfile() and m.name.endswith(".csv")][0]
        df = pd.read_csv(tar.extractfile(member), usecols=["actual_data", "inference_data"])
    actual = _canonical(_decode(df["actual_data"].iloc[0]), h)
    pred = _canonical(_decode(df["inference_data"].iloc[0]), h)
    return torch.tensor(actual, dtype=torch.float32), torch.tensor(pred, dtype=torch.float32)

all_runs = {
    "Baseline Arctan": "result/Arctan/ETTh2/xPatch.1793994273.speed-25.encs.concordia.ca.597126.csv.tar.gz",
    "Original DBLoss": "result/DBLoss/ETTh2/xPatch.1793994361.speed-27.encs.concordia.ca.3195615.csv.tar.gz",
    "DualMinMax (L1+L1)": glob.glob("result/ab/DualMinMaxHybridLoss/ETTh2/*.tar.gz")[0],
    "DualArctanMinMax": glob.glob("result/ab/DualArctanMinMax/ETTh2/*.tar.gz")[0]
}

colors = {
    "Baseline Arctan": "#1f77b4",
    "Original DBLoss": "#d62728",
    "DualMinMax (L1+L1)": "#2ca02c",
    "DualArctanMinMax": "#9467bd"
}

linestyles = {
    "Baseline Arctan": "-",
    "Original DBLoss": "--",
    "DualMinMax (L1+L1)": "-.",
    "DualArctanMinMax": ":"
}

steps = np.arange(1, 97)
data_curves = {}

for name, p in all_runs.items():
    act, pred = load_data(p)
    ps, pt = decomp(pred)
    as_, at = decomp(act)
    
    mse_total = ((pred - act)**2).mean(dim=(0, 2)).numpy()
    mse_trend = ((pt - at)**2).mean(dim=(0, 2)).numpy()
    mse_season = ((ps - as_)**2).mean(dim=(0, 2)).numpy()
    
    data_curves[name] = {
        "total": mse_total,
        "trend": mse_trend,
        "season": mse_season
    }

plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
fig, axes = plt.subplots(1, 3, figsize=(18, 5), dpi=300)

# 1. Total MSE by Step
for name, curves in data_curves.items():
    axes[0].plot(steps, curves["total"], label=name, color=colors[name], linestyle=linestyles[name], linewidth=2.0)
axes[0].set_title("(a) Total Forecast MSE by Step (t = 1 ... 96)", fontsize=13, fontweight="bold")
axes[0].set_xlabel("Forecast Horizon Step (t)", fontsize=11)
axes[0].set_ylabel("MSE", fontsize=11)
axes[0].legend(fontsize=9, loc="upper left")
axes[0].grid(True, linestyle="--", alpha=0.6)

# 2. Trend MSE by Step
for name, curves in data_curves.items():
    axes[1].plot(steps, curves["trend"], label=name, color=colors[name], linestyle=linestyles[name], linewidth=2.0)
axes[1].set_title("(b) Trend Component MSE by Step", fontsize=13, fontweight="bold")
axes[1].set_xlabel("Forecast Horizon Step (t)", fontsize=11)
axes[1].set_ylabel("Trend MSE", fontsize=11)
axes[1].legend(fontsize=9, loc="upper left")
axes[1].grid(True, linestyle="--", alpha=0.6)

# 3. Seasonal MSE by Step
for name, curves in data_curves.items():
    axes[2].plot(steps, curves["season"], label=name, color=colors[name], linestyle=linestyles[name], linewidth=2.0)
axes[2].set_title("(c) Seasonal Component MSE by Step", fontsize=13, fontweight="bold")
axes[2].set_xlabel("Forecast Horizon Step (t)", fontsize=11)
axes[2].set_ylabel("Seasonal MSE", fontsize=11)
axes[2].legend(fontsize=9, loc="upper right")
axes[2].grid(True, linestyle="--", alpha=0.6)

plt.tight_layout()
plt.savefig("figures/error_by_step_horizon.png", bbox_inches="tight")
print("Saved figures/error_by_step_horizon.png")

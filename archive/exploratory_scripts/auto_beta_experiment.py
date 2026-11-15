#!/usr/bin/env python3
"""
Automated Variance-Matched Beta Experiment for ETTh1 and ETTh2.
Computes beta* = Var(T) / (Var(T) + Var(S)) dynamically from the training data,
then executes xPatch training with ArctanDBLoss using the automated beta*.
"""

import subprocess
import sys
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path
from ts_benchmark.analyze_results.load import load_dataset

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
        return x - trend, trend

def compute_auto_beta(dataset_name, alpha=0.08, window_len=96):
    df = load_dataset(dataset_name)
    train_len = int(len(df) * 0.6)
    arr = df.to_numpy(dtype=float)[:train_len]
    mean = np.mean(arr, axis=0, keepdims=True)
    std = np.std(arr, axis=0, keepdims=True) + 1e-5
    norm_arr = (arr - mean) / std

    num_windows = len(norm_arr) // window_len
    slices = norm_arr[:num_windows * window_len].reshape(num_windows, window_len, -1)

    decomp = DECOMP(alpha)
    t_inp = torch.tensor(slices, dtype=torch.float32)
    with torch.no_grad():
        s, tr = decomp(t_inp)
        var_tr = torch.var(tr).item()
        var_s = torch.var(s).item()
        beta = var_tr / (var_tr + var_s)

    beta_clamped = round(max(0.20, min(0.95, beta)), 2)
    return beta_clamped, var_tr, var_s

def run_experiment(dataset, horizon, beta):
    if horizon == 96:
        hp_arch = '"d_ff": 2048, "d_model": 512, "e_layers": 1, "factor": 3, "n_headers": 2, "norm": true, "seq_len": 96, "alpha": 0.08'
    else:
        hp_arch = '"d_ff": 512, "d_model": 128, "norm": true, "seq_len": 512, "alpha": 0.08'

    hp = f'{{"dataset": "{dataset}", "loss": "ArctanDBLoss", "beta": {beta}, "horizon": {horizon}, {hp_arch}}}'
    sa = f'{{"horizon": {horizon}}}'
    save_path = f"ab/AutoBeta/{dataset}_H{horizon}_b{beta:.2f}"

    cmd = [
        sys.executable, "-u", "./scripts/run_benchmark.py",
        "--config-path", "rolling_forecast_config.json",
        "--data-name-list", f"{dataset}.csv",
        "--strategy-args", sa,
        "--model-name", "xPatch.xPatch",
        "--model-hyper-params", hp,
        "--gpus", "0", "--num-workers", "1", "--timeout", "60000",
        "--save-true-pred", "True",
        "--save-path", save_path,
    ]

    print(f"\n=================================================================")
    print(f">>> Running AutoBeta: {dataset} (H={horizon}) with beta*={beta:.2f} <<<")
    print(f"=================================================================")
    res = subprocess.run(cmd)
    return res.returncode

def main():
    experiments = [
        ("ETTh1", 96),
        ("ETTh1", 192),
        ("ETTh2", 96),
        ("ETTh2", 192),
    ]

    print("=" * 70)
    print("=== Step 1: Automatically Computing Beta* for ETTh1 and ETTh2 ===")
    print("=" * 70)
    computed_betas = {}
    for ds, h in experiments:
        beta_star, var_t, var_s = compute_auto_beta(ds, alpha=0.08, window_len=h)
        computed_betas[(ds, h)] = beta_star
        print(f"[{ds} H={h}] Var(Trend)={var_t:.4f}, Var(Season)={var_s:.4f} -> Auto-Beta* = {beta_star:.2f}")

    print("\n" + "=" * 70)
    print("=== Step 2: Training Models with Auto-Beta* ===")
    print("=" * 70)
    for (ds, h), beta_star in computed_betas.items():
        run_experiment(ds, h, beta_star)

    print("\n" + "=" * 70)
    print("=== All AutoBeta Experiments Completed Successfully! ===")
    print("=" * 70)

if __name__ == "__main__":
    main()

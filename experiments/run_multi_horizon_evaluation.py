#!/usr/bin/env python3
"""
Multi-Horizon Benchmark Evaluator for xPatch.
Evaluates forecasting performance across multiple prediction horizons H in {96, 192, 336, 720}
comparing Pure Arctan Baseline, Canonical ArctanDBLoss, and Tuned Best Combos.
Designed for execution inside SLURM batch jobs.
"""

import os
import sys
import time
import json
import glob
import argparse
import subprocess
from pathlib import Path
from typing import Dict, List, Any, Tuple
import pandas as pd
import numpy as np

PYTHON_EXEC = "/speed-scratch/j_elbeti/myconda/bin/python"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAVE_BASE = "result/multi_horizon"

TUNED_CONFIGS = {
    "ETTh1": [
        {"name": "Tuned_ArctanDB_a0.20_b0.80", "loss": "ArctanDBLoss", "alpha": 0.20, "beta": 0.80},
        {"name": "Tuned_ArctanDB_a0.30_b0.80", "loss": "ArctanDBLoss", "alpha": 0.30, "beta": 0.80},
    ],
    "ETTh2": [
        {"name": "Tuned_ArctanDB_a0.40_b0.80", "loss": "ArctanDBLoss", "alpha": 0.40, "beta": 0.80},
        {"name": "Tuned_ArctanDB_a0.50_b0.80", "loss": "ArctanDBLoss", "alpha": 0.50, "beta": 0.80},
    ],
    "ETTm2": [
        {"name": "Tuned_ArctanDB_a0.08_b0.90", "loss": "ArctanDBLoss", "alpha": 0.08, "beta": 0.90},
        {"name": "Tuned_ArctanDB_a0.15_b0.90", "loss": "ArctanDBLoss", "alpha": 0.15, "beta": 0.90},
    ],
    "ETTm1": [
        {"name": "Tuned_ArctanDB_a0.08_b0.80", "loss": "ArctanDBLoss", "alpha": 0.08, "beta": 0.80},
        {"name": "Tuned_ArctanDB_a0.15_b0.80", "loss": "ArctanDBLoss", "alpha": 0.15, "beta": 0.80},
    ],
    "Weather": [
        {"name": "Tuned_ArctanDB_a0.08_b0.80", "loss": "ArctanDBLoss", "alpha": 0.08, "beta": 0.80},
        {"name": "Tuned_ArctanDB_a0.15_b0.80", "loss": "ArctanDBLoss", "alpha": 0.15, "beta": 0.80},
    ],
    "Traffic": [
        {"name": "Tuned_ArctanDB_a0.08_b0.80", "loss": "ArctanDBLoss", "alpha": 0.08, "beta": 0.80},
        {"name": "Tuned_ArctanDB_a0.15_b0.80", "loss": "ArctanDBLoss", "alpha": 0.15, "beta": 0.80},
    ],
    "Solar": [
        {"name": "Tuned_ArctanDB_a0.08_b0.80", "loss": "ArctanDBLoss", "alpha": 0.08, "beta": 0.80},
        {"name": "Tuned_ArctanDB_a0.15_b0.80", "loss": "ArctanDBLoss", "alpha": 0.15, "beta": 0.80},
    ],
    "ILI": [
        {"name": "Tuned_ArctanDB_a0.20_b0.80", "loss": "ArctanDBLoss", "alpha": 0.20, "beta": 0.80},
        {"name": "Tuned_ArctanDB_a0.30_b0.80", "loss": "ArctanDBLoss", "alpha": 0.30, "beta": 0.80},
    ],
    "Exchange": [
        {"name": "Tuned_ArctanDB_a0.08_b0.80", "loss": "ArctanDBLoss", "alpha": 0.08, "beta": 0.80},
        {"name": "Tuned_ArctanDB_a0.20_b0.80", "loss": "ArctanDBLoss", "alpha": 0.20, "beta": 0.80},
    ],
}


def parse_report_file(csv_path: Path) -> Tuple[float, float]:
    df = pd.read_csv(csv_path)
    mse = float(df[df["metric_name"] == "mse_norm"].iloc[0, 2])
    mae = float(df[df["metric_name"] == "mae_norm"].iloc[0, 2])
    return mse, mae


def run_benchmark_task(
    dataset: str,
    horizon: int,
    loss: str,
    alpha: float,
    beta: float,
    setting_name: str,
    gpu_id: int = 0,
) -> Tuple[float, float]:
    save_rel = f"{SAVE_BASE}/{dataset}/h{horizon}_{setting_name}"
    save_full = PROJECT_ROOT / save_rel
    save_alt = PROJECT_ROOT / "result" / save_rel

    reports = list(save_full.glob("*test_report*.csv")) or list(save_alt.glob("*test_report*.csv"))
    if reports:
        print(f"[{dataset} | H={horizon}] Found existing report for {setting_name}: {reports[0].name}", flush=True)
        return parse_report_file(reports[0])

    print(f"\n=================================================================", flush=True)
    print(f">>> [{dataset} | H={horizon}] Running {setting_name} (Loss={loss}, α={alpha}, β={beta}) <<<", flush=True)
    print(f"=================================================================", flush=True)

    # Per-horizon architecture hyperparameters
    if dataset == "ILI":
        hp_dict = {
            "dataset": dataset,
            "loss": loss,
            "horizon": horizon,
            "batch_size": 64,
            "lr": 0.001 if horizon == 24 else 0.0001,
            "norm": True,
            "seq_len": 104,
        }
    elif dataset == "Exchange":
        hp_dict = {
            "dataset": dataset,
            "loss": loss,
            "horizon": horizon,
            "batch_size": 64,
            "lr": 0.0001,
            "norm": True,
            "seq_len": 96,
        }
    elif horizon == 96:
        hp_dict = {
            "dataset": dataset,
            "loss": loss,
            "horizon": horizon,
            "d_ff": 2048,
            "d_model": 512,
            "e_layers": 1,
            "factor": 3,
            "n_headers": 2,
            "norm": True,
            "seq_len": 96,
        }
    elif horizon == 192:
        hp_dict = {
            "dataset": dataset,
            "loss": loss,
            "horizon": horizon,
            "d_ff": 512,
            "d_model": 128,
            "norm": True,
            "seq_len": 512,
        }
    else:  # 336 or 720
        hp_dict = {
            "dataset": dataset,
            "loss": loss,
            "horizon": horizon,
            "batch_size": 64,
            "d_ff": 512,
            "d_model": 128,
            "lr": 0.0001,
            "norm": True,
            "seq_len": 512,
        }

    if alpha is not None:
        hp_dict["alpha"] = alpha
    if beta is not None:
        hp_dict["beta"] = beta

    strategy_dict = {"horizon": horizon}

    cmd = [
        PYTHON_EXEC, "-u", "./scripts/run_benchmark.py",
        "--config-path", "config/rolling_forecast_config.json",
        "--data-name-list", f"{dataset}.csv",
        "--strategy-args", json.dumps(strategy_dict),
        "--model-name", "xPatch.xPatch",
        "--model-hyper-params", json.dumps(hp_dict),
        "--gpus", "0",
        "--num-workers", "1",
        "--timeout", "60000",
        "--save-true-pred", "False" if dataset in ["Solar", "Traffic"] else "True",
        "--save-path", save_rel,
    ]

    env = os.environ.copy()
    if "CUDA_VISIBLE_DEVICES" not in env:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    env["PYTHONUNBUFFERED"] = "1"

    t0 = time.time()
    res = subprocess.run(cmd, cwd=PROJECT_ROOT, env=env)
    elapsed = time.time() - t0

    if res.returncode != 0:
        raise RuntimeError(f"Run failed for {dataset} H={horizon} ({setting_name}) with code {res.returncode}")

    reports = list(save_full.glob("*test_report*.csv")) or list(save_alt.glob("*test_report*.csv"))
    if not reports:
        raise FileNotFoundError(f"Could not locate generated report in {save_full}")

    mse, mae = parse_report_file(reports[0])
    print(f"[{dataset} | H={horizon}] SUCCESS: {setting_name} completed in {elapsed:.1f}s -> MSE: {mse:.5f}, MAE: {mae:.5f}", flush=True)
    return mse, mae


def main():
    parser = argparse.ArgumentParser(description="Multi-Horizon Evaluation for xPatch")
    parser.add_argument("--dataset", type=str, required=True,
                        choices=["ETTh1", "ETTh2", "ETTm1", "ETTm2", "Weather", "Traffic", "Solar", "Electricity", "ILI", "Exchange"],
                        help="Dataset to benchmark")
    parser.add_argument("--horizons", nargs="+", type=int, default=None,
                        help="Horizons to evaluate (default: 24 36 48 60 for ILI, 96 192 336 720 for others)")
    parser.add_argument("--gpu", type=int, default=0,
                        help="GPU device index")
    args = parser.parse_args()

    ds = args.dataset
    if args.horizons is not None:
        horizons = args.horizons
    elif ds == "ILI":
        horizons = [24, 36, 48, 60]
    else:
        horizons = [96, 192, 336, 720]
    print("=" * 80, flush=True)
    print(f"=== Starting Multi-Horizon Benchmark: {ds} ===", flush=True)
    print(f"Horizons: {horizons}", flush=True)
    print(f"Host:     {os.uname().nodename}", flush=True)
    print("=" * 80, flush=True)

    results = []
    total_configs = len(horizons) * (2 + len(TUNED_CONFIGS.get(ds, [])))
    config_idx = 0

    for h in horizons:
        print(f"\n=======================================================", flush=True)
        print(f">>> Beginning Horizon H={h} Benchmark Suite <<<", flush=True)
        print(f"=======================================================", flush=True)

        # 1. Pure Arctan Baseline
        config_idx += 1
        print(f"[{config_idx}/{total_configs}] Running Pure Arctan Baseline...", flush=True)
        arc_mse, arc_mae = run_benchmark_task(
            dataset=ds,
            horizon=h,
            loss="ArctanLoss",
            alpha=None,
            beta=None,
            setting_name="Pure_Arctan_Baseline",
            gpu_id=args.gpu,
        )
        results.append({
            "dataset": ds,
            "horizon": h,
            "setting": "Pure Arctan (Baseline)",
            "loss": "ArctanLoss",
            "alpha": np.nan,
            "beta": np.nan,
            "mse": arc_mse,
            "mae": arc_mae,
            "pct_delta_vs_arctan": 0.0,
            "pct_delta_mae_vs_arctan": 0.0,
        })

        # 2. Canonical ArctanDBLoss (alpha=0.08, beta=0.50)
        config_idx += 1
        print(f"[{config_idx}/{total_configs}] Running Canonical ArctanDBLoss (α=0.08, β=0.50)...", flush=True)
        canon_mse, canon_mae = run_benchmark_task(
            dataset=ds,
            horizon=h,
            loss="ArctanDBLoss",
            alpha=0.08,
            beta=0.50,
            setting_name="Canonical_ArctanDB_a0.08_b0.50",
            gpu_id=args.gpu,
        )
        pct_d_mse = ((canon_mse - arc_mse) / arc_mse) * 100.0
        pct_d_mae = ((canon_mae - arc_mae) / arc_mae) * 100.0
        results.append({
            "dataset": ds,
            "horizon": h,
            "setting": "Canonical ArctanDB (α=0.08, β=0.50)",
            "loss": "ArctanDBLoss",
            "alpha": 0.08,
            "beta": 0.50,
            "mse": canon_mse,
            "mae": canon_mae,
            "pct_delta_vs_arctan": pct_d_mse,
            "pct_delta_mae_vs_arctan": pct_d_mae,
        })

        # 3. Tuned Configurations
        for cfg in TUNED_CONFIGS.get(ds, []):
            config_idx += 1
            c_name = cfg["name"]
            c_loss = cfg["loss"]
            c_alpha = cfg["alpha"]
            c_beta = cfg["beta"]

            print(f"[{config_idx}/{total_configs}] Running Tuned Configuration: {c_name}...", flush=True)
            combo_mse, combo_mae = run_benchmark_task(
                dataset=ds,
                horizon=h,
                loss=c_loss,
                alpha=c_alpha,
                beta=c_beta,
                setting_name=c_name,
                gpu_id=args.gpu,
            )
            pct_d_mse = ((combo_mse - arc_mse) / arc_mse) * 100.0
            pct_d_mae = ((combo_mae - arc_mae) / arc_mae) * 100.0
            results.append({
                "dataset": ds,
                "horizon": h,
                "setting": f"Tuned ArctanDB (α={c_alpha:.2f}, β={c_beta:.2f})",
                "loss": c_loss,
                "alpha": c_alpha,
                "beta": c_beta,
                "mse": combo_mse,
                "mae": combo_mae,
                "pct_delta_vs_arctan": pct_d_mse,
                "pct_delta_mae_vs_arctan": pct_d_mae,
            })

    # Save CSV
    df = pd.DataFrame(results)
    out_dir = PROJECT_ROOT / "figures" / "multi_horizon"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"multi_horizon_{ds}_results.csv"
    df.to_csv(out_file, index=False)
    print(f"\n[Finished] Multi-horizon results saved to: {out_file}", flush=True)

    # Print summary table
    print("\n" + "=" * 95, flush=True)
    print(f"=== MULTI-HORIZON BENCHMARK SUMMARY: {ds} ===", flush=True)
    print("=" * 95, flush=True)
    print(f"{'Horizon':<8} | {'Setting':<36} | {'MSE':<9} | {'MAE':<9} | {'% Δ MSE vs. Arctan':<20}", flush=True)
    print("-" * 95, flush=True)
    for _, row in df.iterrows():
        print(f"H={row['horizon']:<6} | {row['setting']:<36} | {row['mse']:<9.5f} | {row['mae']:<9.5f} | {row['pct_delta_vs_arctan']:+6.2f}%", flush=True)
    print("=" * 95, flush=True)


if __name__ == "__main__":
    main()

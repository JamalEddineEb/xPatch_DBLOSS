#!/usr/bin/env python3
"""
Evaluate Joint Optimal (Alpha, Beta) Combinations for xPatch with ArctanDBLoss.
Measures performance improvements across ETTh1, ETTh2, and ETTm2 compared against:
  1. Pure Arctan Baseline
  2. Canonical ArctanDBLoss (alpha=0.08, beta=0.50)
  3. 1D Best Alpha (alpha*, beta=0.50)
  4. 1D Best Beta (alpha=0.08, beta*)
  5. Joint Combinations (alpha*, beta*) + basin candidates
"""

import os
import sys
import time
import json
import glob
import subprocess
from pathlib import Path
from typing import List, Dict, Any, Tuple
import pandas as pd
import numpy as np

PYTHON_EXEC = "/speed-scratch/j_elbeti/myconda/bin/python"
PROJECT_ROOT = Path(__file__).resolve().parents[2]
SAVE_BASE = "result/sensitivity/best_combos"

COMBOS = {
    "ETTh1": [
        {"alpha": 0.30, "beta": 0.80, "tag": "joint_optimal_a0.30_b0.80"},
        {"alpha": 0.20, "beta": 0.80, "tag": "neighbor_a0.20_b0.80"},
        {"alpha": 0.40, "beta": 0.80, "tag": "neighbor_a0.40_b0.80"},
        {"alpha": 0.30, "beta": 0.70, "tag": "neighbor_a0.30_b0.70"},
        {"alpha": 0.30, "beta": 0.90, "tag": "neighbor_a0.30_b0.90"},
    ],
    "ETTh2": [
        {"alpha": 0.40, "beta": 0.80, "tag": "joint_optimal_a0.40_b0.80"},
        {"alpha": 0.30, "beta": 0.80, "tag": "neighbor_a0.30_b0.80"},
        {"alpha": 0.50, "beta": 0.80, "tag": "neighbor_a0.50_b0.80"},
        {"alpha": 0.40, "beta": 0.70, "tag": "neighbor_a0.40_b0.70"},
        {"alpha": 0.40, "beta": 0.90, "tag": "neighbor_a0.40_b0.90"},
    ],
    "ETTm2": [
        {"alpha": 0.08, "beta": 0.90, "tag": "joint_optimal_a0.08_b0.90"},
        {"alpha": 0.05, "beta": 0.90, "tag": "neighbor_a0.05_b0.90"},
        {"alpha": 0.15, "beta": 0.90, "tag": "neighbor_a0.15_b0.90"},
        {"alpha": 0.20, "beta": 0.90, "tag": "neighbor_a0.20_b0.90"},
        {"alpha": 0.08, "beta": 0.80, "tag": "neighbor_a0.08_b0.80"},
    ],
}


def parse_report_file(csv_path: Path) -> Tuple[float, float]:
    df = pd.read_csv(csv_path)
    mse = float(df[df["metric_name"] == "mse_norm"].iloc[0, 2])
    mae = float(df[df["metric_name"] == "mae_norm"].iloc[0, 2])
    return mse, mae


def run_experiment(dataset: str, alpha: float, beta: float, tag: str, gpu_id: int = 0) -> Tuple[float, float]:
    save_path = f"{SAVE_BASE}/{dataset}/{tag}"
    full_save_dir = PROJECT_ROOT / save_path
    
    # Check if already completed
    reports = list(full_save_dir.glob("*test_report*.csv"))
    if not reports:
        # Check result/result/
        alt_save_dir = PROJECT_ROOT / "result" / save_path
        reports = list(alt_save_dir.glob("*test_report*.csv"))

    if reports:
        print(f"[{dataset}] Found existing report for {tag}: {reports[0].name}")
        return parse_report_file(reports[0])

    print(f"\n>>> Running {dataset} combo: alpha={alpha}, beta={beta} ({tag}) on GPU {gpu_id} <<<")
    hp_dict = {
        "dataset": dataset,
        "loss": "ArctanDBLoss",
        "horizon": 96,
        "alpha": alpha,
        "beta": beta,
        "d_ff": 2048 if 96 == 96 else 512,
        "d_model": 512 if 96 == 96 else 128,
        "e_layers": 1,
        "factor": 3,
        "n_headers": 2,
        "norm": True,
        "seq_len": 96,
    }
    strategy_dict = {"horizon": 96}

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    env["PYTHONUNBUFFERED"] = "1"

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
        "--save-true-pred", "False",
        "--save-path", save_path,
    ]

    t0 = time.time()
    res = subprocess.run(cmd, cwd=PROJECT_ROOT, env=env)
    elapsed = time.time() - t0

    if res.returncode != 0:
        raise RuntimeError(f"Run failed for {dataset} ({tag}) with code {res.returncode}")

    reports = list(full_save_dir.glob("*test_report*.csv"))
    if not reports:
        alt_save_dir = PROJECT_ROOT / "result" / save_path
        reports = list(alt_save_dir.glob("*test_report*.csv"))
    
    if not reports:
        raise FileNotFoundError(f"Could not find test report in {full_save_dir}")

    mse, mae = parse_report_file(reports[0])
    print(f"[{dataset}] {tag} finished in {elapsed:.1f}s -> MSE: {mse:.5f}, MAE: {mae:.5f}")
    return mse, mae


def main():
    try:
        import resource
        resource.setrlimit(resource.RLIMIT_DATA, (resource.RLIM_INFINITY, resource.RLIM_INFINITY))
    except Exception:
        pass

    print("=" * 80)
    print("=== Testing Best Hyperparameter Combinations on ETTh1, ETTh2, ETTm2 ===")
    print("=" * 80)

    # 1. Baseline & Prior 1D Sweep Reference Values
    baselines = {
        "ETTh1": {
            "pure_arctan": (0.38110, 0.38915),
            "canonical_db": (0.37666, 0.39704),  # alpha=0.08, beta=0.50
            "1d_best_alpha": (0.37602, 0.39226), # alpha=0.30, beta=0.50
            "1d_best_beta": (0.37386, 0.39493),  # alpha=0.08, beta=0.80
        },
        "ETTh2": {
            "pure_arctan": (0.28677, 0.33169),
            "canonical_db": (0.28686, 0.33296),  # alpha=0.08, beta=0.50
            "1d_best_alpha": (0.28533, 0.33222), # alpha=0.40, beta=0.50
            "1d_best_beta": (0.28187, 0.33047),  # alpha=0.08, beta=0.80
        },
        "ETTm2": {
            "pure_arctan": (0.17288, 0.25216),
            "canonical_db": (0.17305, 0.25217),  # alpha=0.08, beta=0.50
            "1d_best_alpha": (0.17305, 0.25217), # alpha=0.08, beta=0.50
            "1d_best_beta": (0.17102, 0.25195),  # alpha=0.08, beta=0.90
        },
    }

    all_results = []

    for ds, combo_list in COMBOS.items():
        print(f"\n--- Evaluating {ds} ---")
        base_mse, base_mae = baselines[ds]["pure_arctan"]
        canon_mse, canon_mae = baselines[ds]["canonical_db"]
        a_star_mse, a_star_mae = baselines[ds]["1d_best_alpha"]
        b_star_mse, b_star_mae = baselines[ds]["1d_best_beta"]

        # Add references to results list
        all_results.append({
            "dataset": ds,
            "setting": "1. Pure Arctan (Baseline)",
            "alpha": np.nan,
            "beta": np.nan,
            "mse": base_mse,
            "mae": base_mae,
            "pct_delta_vs_arctan": 0.0,
            "pct_delta_vs_canonical_db": ((base_mse - canon_mse) / canon_mse) * 100.0,
            "is_best": False,
        })
        all_results.append({
            "dataset": ds,
            "setting": "2. Canonical ArctanDB (α=0.08, β=0.50)",
            "alpha": 0.08,
            "beta": 0.50,
            "mse": canon_mse,
            "mae": canon_mae,
            "pct_delta_vs_arctan": ((canon_mse - base_mse) / base_mse) * 100.0,
            "pct_delta_vs_canonical_db": 0.0,
            "is_best": False,
        })
        all_results.append({
            "dataset": ds,
            "setting": f"3. 1D Best Alpha (α*, β=0.50)",
            "alpha": 0.30 if ds == "ETTh1" else (0.40 if ds == "ETTh2" else 0.08),
            "beta": 0.50,
            "mse": a_star_mse,
            "mae": a_star_mae,
            "pct_delta_vs_arctan": ((a_star_mse - base_mse) / base_mse) * 100.0,
            "pct_delta_vs_canonical_db": ((a_star_mse - canon_mse) / canon_mse) * 100.0,
            "is_best": False,
        })
        all_results.append({
            "dataset": ds,
            "setting": f"4. 1D Best Beta (α=0.08, β*)",
            "alpha": 0.08,
            "beta": 0.80 if ds in ["ETTh1", "ETTh2"] else 0.90,
            "mse": b_star_mse,
            "mae": b_star_mae,
            "pct_delta_vs_arctan": ((b_star_mse - base_mse) / base_mse) * 100.0,
            "pct_delta_vs_canonical_db": ((b_star_mse - canon_mse) / canon_mse) * 100.0,
            "is_best": False,
        })

        # Run candidate combos
        for item in combo_list:
            a = item["alpha"]
            b = item["beta"]
            tag = item["tag"]
            mse, mae = run_experiment(ds, a, b, tag, gpu_id=0)

            pct_vs_arc = ((mse - base_mse) / base_mse) * 100.0
            pct_vs_canon = ((mse - canon_mse) / canon_mse) * 100.0

            all_results.append({
                "dataset": ds,
                "setting": f"Combo (α={a:.2f}, β={b:.2f}) [{tag}]",
                "alpha": a,
                "beta": b,
                "mse": mse,
                "mae": mae,
                "pct_delta_vs_arctan": pct_vs_arc,
                "pct_delta_vs_canonical_db": pct_vs_canon,
                "is_best": False,
            })

    res_df = pd.DataFrame(all_results)

    # Mark the best MSE row per dataset
    for ds in COMBOS.keys():
        sub_idx = res_df[res_df["dataset"] == ds].index
        best_row_idx = res_df.loc[sub_idx, "mse"].idxmin()
        res_df.loc[best_row_idx, "is_best"] = True

    out_csv = PROJECT_ROOT / "figures" / "sensitivity" / "best_combos_comparison.csv"
    res_df.to_csv(out_csv, index=False)
    print(f"\n[Done] Saved full comparison table to: {out_csv}")

    # Generate print summary
    print("\n" + "=" * 95)
    print("=== SUMMARY OF BEST COMBOS & PERFORMANCE COMPARISON ===")
    print("=" * 95)
    for ds in COMBOS.keys():
        sub = res_df[res_df["dataset"] == ds]
        base_mse = sub[sub["setting"].str.contains("Pure Arctan")]["mse"].values[0]
        best_row = sub[sub["is_best"]].iloc[0]

        print(f"\nDataset: {ds}")
        print(f"  - Pure Arctan Baseline MSE : {base_mse:.5f}")
        print(f"  - Overall Best Performer   : {best_row['setting']}")
        print(f"  - Best MSE Achieved        : {best_row['mse']:.5f} (MAE: {best_row['mae']:.5f})")
        print(f"  - % Delta vs. Pure Arctan  : {best_row['pct_delta_vs_arctan']:+.2f}% (MSE Reduction)")
        print(f"  - % Delta vs. Canonical DB : {best_row['pct_delta_vs_canonical_db']:+.2f}%")

        # Compare 1D Best Beta vs Joint Best Combo
        b1d_mse = sub[sub["setting"].str.contains("1D Best Beta")]["mse"].values[0]
        gain_over_1d = ((best_row["mse"] - b1d_mse) / b1d_mse) * 100.0
        print(f"  - Extra Gain vs. 1D-Tuned  : {gain_over_1d:+.2f}%")

    print("\n" + "=" * 95)


if __name__ == "__main__":
    main()

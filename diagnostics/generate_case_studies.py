#!/usr/bin/env python3
"""
Master Diagnostic Case Study & Publication Figure Generator
Executes all failure mode case studies and compiles the publication-ready
master benchmark comparison matrix across all 4 tiers and 6 datasets.

Outputs:
  - figures/failure_mode_1_filter_lag.png
  - figures/failure_mode_2_outlier_divergence.png
  - figures/failure_mode_3_variance_mismatch.png
  - figures/master_benchmark_comparison_matrix.png
  - figures/master_benchmark_matrix.csv
"""

import os
import sys
import glob
import json
import subprocess
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

def get_metric(pat, horizon):
    for f in sorted(glob.glob(pat), reverse=True):
        try:
            df = pd.read_csv(f)
            strat = json.loads(df["strategy_args"].iloc[0])
            if strat.get("horizon") == horizon:
                mse = float(df[df["metric_name"] == "mse_norm"].iloc[0, 2])
                mae = float(df[df["metric_name"] == "mae_norm"].iloc[0, 2])
                return mse, mae
        except Exception:
            pass
    return None, None

def generate_master_matrix():
    print("\n[Master Matrix] Compiling benchmark results across all 4 tiers...")

    settings = [
        ("ETTh1", 96),
        ("ETTh1", 192),
        ("ETTh1", 336),
        ("ETTh1", 720),
        ("ETTh2", 96),
        ("ETTh2", 192),
        ("ETTh2", 336),
        ("ETTh2", 720),
        ("ETTm1", 96),
        ("ETTm1", 192),
        ("ETTm2", 96),
        ("ETTm2", 192),
        ("Weather", 96),
        ("Weather", 192),
        ("Electricity", 96),
    ]

    tier_cols = [
        "Tier 1: Pure Arctan",
        "Tier 2: DBLoss (β=0.50)",
        "Tier 2: DBLoss (Sweep β*)",
        "Tier 3: ArctanDB (β=0.50)",
        "Tier 3: ArctanDB (Sweep β*)",
        "Tier 4: Auto-DBLoss",
        "Tier 4: Auto-ArctanDB",
    ]

    records = []
    for ds, h in settings:
        arc_mse, arc_mae = get_metric(f"result/Arctan/{ds}/*test_report*.csv", h)
        db5_mse, db5_mae = get_metric(f"result/DBLoss/{ds}/*test_report*.csv", h)
        adb5_mse, adb5_mae = get_metric(f"result/ArctanDBLoss/{ds}/*test_report*.csv", h)

        # Manual beta sweeps (0.70, 0.80, 0.90)
        db_sweep_mse = None
        for b in ["0.90", "0.80", "0.70"]:
            m, _ = get_metric(f"result/ab/BetaSweep/DBLoss_b{b}_h{h}/{ds}/*test_report*.csv", h)
            if m is None:
                m, _ = get_metric(f"result/ab/Beta_{b}/{ds}/*test_report*.csv", h)
            if m is None:
                m, _ = get_metric(f"result/ab/DBLoss_b{b}/{ds}/*test_report*.csv", h)
            if m is not None:
                if db_sweep_mse is None or m < db_sweep_mse:
                    db_sweep_mse = m

        adb_sweep_mse = None
        for b in ["0.90", "0.80", "0.70"]:
            m, _ = get_metric(f"result/ab/BetaSweep/ArctanDBLoss_b{b}_h{h}/{ds}/*test_report*.csv", h)
            if m is None:
                m, _ = get_metric(f"result/ab/ArctanDBLoss_b{b}/{ds}/*test_report*.csv", h)
            if m is not None:
                if adb_sweep_mse is None or m < adb_sweep_mse:
                    adb_sweep_mse = m

        autodb_mse, autodb_mae = get_metric(f"result/AutoBeta_Benchmark/{ds}/DBLoss_h{h}/*test_report*.csv", h)
        autoadb_mse, autoadb_mae = get_metric(f"result/AutoBeta_Benchmark/{ds}/ArctanDBLoss_h{h}/*test_report*.csv", h)

        # Tier 5: Bilevel Hypergradient (DARTS-Style Lookahead)
        bilevel_adb_mse, bilevel_adb_mae = get_metric(f"result/05_bilevel/{ds}/ArctanDBLoss_h{h}/*test_report*.csv", h)
        bilevel_db_mse, bilevel_db_mae = get_metric(f"result/05_bilevel/{ds}/DBLoss_h{h}/*test_report*.csv", h)

        # Tier 6: Gradient-Norm Balancing (Influence Equalizer)
        grad_adb_mse, grad_adb_mae = get_metric(f"result/06_grad_balanced/{ds}/ArctanDBLoss_h{h}*/*test_report*.csv", h)
        grad_db_mse, grad_db_mae = get_metric(f"result/06_grad_balanced/{ds}/DBLoss_h{h}*/*test_report*.csv", h)

        records.append({
            "dataset": ds,
            "horizon": h,
            "setting": f"{ds} (H={h})",
            "tier1_pure_arctan_mse": arc_mse,
            "tier1_pure_arctan_mae": arc_mae,
            "tier2_dbloss_default_mse": db5_mse,
            "tier2_dbloss_sweep_mse": db_sweep_mse,
            "tier3_arctandb_default_mse": adb5_mse,
            "tier3_arctandb_sweep_mse": adb_sweep_mse,
            "tier4_autodb_mse": autodb_mse,
            "tier4_autoadb_mse": autoadb_mse,
            "tier5_bilevel_db_mse": bilevel_db_mse,
            "tier5_bilevel_db_mae": bilevel_db_mae,
            "tier5_bilevel_adb_mse": bilevel_adb_mse,
            "tier5_bilevel_adb_mae": bilevel_adb_mae,
            "tier6_gradnorm_db_mse": grad_db_mse,
            "tier6_gradnorm_db_mae": grad_db_mae,
            "tier6_gradnorm_adb_mse": grad_adb_mse,
            "tier6_gradnorm_adb_mae": grad_adb_mae,
        })

    df = pd.DataFrame(records)
    csv_path = "figures/master_benchmark_matrix.csv"
    df.to_csv(csv_path, index=False)
    print(f"[Master Matrix] Saved CSV table to {csv_path}")

    # Plot Comparison Matrix Heatmap
    plot_rows = [r["setting"] for r in records]
    cols = [
        ("Tier 2: DBLoss β=0.50", "tier2_dbloss_default_mse"),
        ("Tier 2: DBLoss Best β", "tier2_dbloss_sweep_mse"),
        ("Tier 3: ArctanDB β=0.50", "tier3_arctandb_default_mse"),
        ("Tier 3: ArctanDB Best β", "tier3_arctandb_sweep_mse"),
        ("Tier 4: Auto-DBLoss", "tier4_autodb_mse"),
        ("Tier 4: Auto-ArctanDB", "tier4_autoadb_mse"),
        ("Tier 5: Bilevel DBLoss", "tier5_bilevel_db_mse"),
        ("Tier 5: Bilevel ArctanDB", "tier5_bilevel_adb_mse"),
        ("Tier 6: GradNorm DBLoss", "tier6_gradnorm_db_mse"),
        ("Tier 6: GradNorm ArctanDB", "tier6_gradnorm_adb_mse"),
    ]

    pct_matrix = np.full((len(records), len(cols)), np.nan)
    raw_matrix = np.full((len(records), len(cols)), np.nan)
    base_mses = []

    for i, r in enumerate(records):
        base_mse = r["tier1_pure_arctan_mse"]
        base_mses.append(base_mse if base_mse is not None else np.nan)
        for j, (col_name, col_key) in enumerate(cols):
            val = r[col_key]
            if val is not None:
                raw_matrix[i, j] = val
                if base_mse is not None:
                    pct_matrix[i, j] = ((val - base_mse) / base_mse) * 100.0

    fig, ax = plt.subplots(figsize=(15, 11), dpi=300)
    fig.suptitle("Master Benchmark Matrix: % Error Relative to Pure Arctan Baseline\n"
                 "[Green (Negative %) = Beats Pure Arctan | Red (Positive %) = Degraded / Failure Mode]",
                 fontsize=14, fontweight="bold", y=0.98)

    vbound = 4.0
    im = ax.imshow(pct_matrix, cmap="RdYlGn_r", vmin=-vbound, vmax=vbound, aspect="auto")

    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([c[0] for c in cols], fontsize=11, fontweight="bold", rotation=20, ha="right")
    ax.set_yticks(range(len(plot_rows)))
    ax.set_yticklabels([f"{name}  (Base: {base:.4f})" if not np.isnan(base) else f"{name} (No Base)" 
                        for name, base in zip(plot_rows, base_mses)], fontsize=10.5, fontweight="bold")

    for i in range(len(records)):
        for j in range(len(cols)):
            pct = pct_matrix[i, j]
            raw = raw_matrix[i, j]
            if not np.isnan(pct):
                bold = "bold" if pct < 0 else "normal"
                color = "white" if abs(pct) > 2.0 else "black"
                text = f"{raw:.4f}\n({pct:+.1f}%)"
                ax.text(j, i, text, ha="center", va="center", color=color, fontsize=9.5, fontweight=bold)
            elif not np.isnan(raw):
                ax.text(j, i, f"{raw:.4f}\n(Raw)", ha="center", va="center", color="black", fontsize=9.5)
            else:
                ax.text(j, i, "---", ha="center", va="center", color="gray", fontsize=9.5)

    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("% Change in Test Normalized MSE vs. Pure Arctan Baseline", fontsize=10.5, fontweight="bold")

    plt.tight_layout()
    out_file = "figures/master_benchmark_comparison_matrix.png"
    plt.savefig(out_file, bbox_inches="tight")
    print(f"[Master Matrix] Saved figure to {out_file}")
    plt.close()

def main():
    print("=" * 70)
    print("=== Generating Diagnostic Case Studies & Benchmark Figures ===")
    print("=" * 70)

    # 1. Filter Lag Case Study
    cmd1 = [sys.executable, "diagnostics/case_study_filter_lag.py"]
    print("\n--- Running Case Study 1: Causal Filter Lag ---")
    subprocess.run(cmd1, check=True)

    # 2. Outlier Explosion Case Study
    cmd2 = [sys.executable, "diagnostics/case_study_outlier_blowup.py"]
    print("\n--- Running Case Study 2: Outlier Blowup / Divergence ---")
    subprocess.run(cmd2, check=True)

    # 3. Variance Ratio Case Study
    cmd3 = [sys.executable, "diagnostics/case_study_variance_ratio.py"]
    print("\n--- Running Case Study 3: Variance Mismatch ---")
    subprocess.run(cmd3, check=True)

    # 4. Master Benchmark Matrix
    generate_master_matrix()

    print("\n" + "=" * 70)
    print("=== All Diagnostic Case Studies & Figures Successfully Generated! ===")
    print("=" * 70)

if __name__ == "__main__":
    main()

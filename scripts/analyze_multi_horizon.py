#!/usr/bin/env python3
"""
Multi-Horizon Analysis and Visualization for xPatch Decomposition Losses.
Collates results across horizons H in {96, 192, 336, 720} for ETTh1, ETTh2, and ETTm2,
computes performance improvements vs. Pure Arctan Baseline, and generates publication plots.
"""

import os
import sys
import glob
import json
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = PROJECT_ROOT / "figures" / "multi_horizon"
RESULT_DIR = PROJECT_ROOT / "result" / "multi_horizon"

DATASETS = ["ETTh1", "ETTh2", "ETTm1", "ETTm2", "Weather", "Solar", "Exchange", "ILI"]
HORIZONS = [96, 192, 336, 720]


def parse_report_file(csv_path: Path) -> Tuple[Optional[float], Optional[float]]:
    try:
        df = pd.read_csv(csv_path)
        mse_row = df[df["metric_name"] == "mse_norm"]
        mae_row = df[df["metric_name"] == "mae_norm"]
        mse = float(mse_row.iloc[0, 2]) if not mse_row.empty else None
        mae = float(mae_row.iloc[0, 2]) if not mae_row.empty else None
        return mse, mae
    except Exception:
        return None, None


def find_report_in_dirs(dataset: str, subfolder_prefix: str) -> Optional[Tuple[float, float]]:
    candidates = [
        RESULT_DIR / dataset / f"{subfolder_prefix}*" / "*test_report*.csv",
        PROJECT_ROOT / "result" / "result" / "multi_horizon" / dataset / f"{subfolder_prefix}*" / "*test_report*.csv",
        PROJECT_ROOT / "result" / "sensitivity" / dataset / f"{subfolder_prefix}*" / "*test_report*.csv",
    ]
    for cand in candidates:
        matched = sorted(glob.glob(str(cand)), reverse=True)
        for m in matched:
            mse, mae = parse_report_file(Path(m))
            if mse is not None:
                return mse, mae
    return None


def collect_multi_horizon_data() -> pd.DataFrame:
    records = []

    for ds in DATASETS:
        # Check if individual dataset result file was already generated
        csv_file = OUT_DIR / f"multi_horizon_{ds}_results.csv"
        if csv_file.exists():
            ds_df = pd.read_csv(csv_file)
            ds_df["setting"] = ds_df["setting"].str.replace("Tuned Combo", "Tuned ArctanDB")
            records.extend(ds_df.to_dict(orient="records"))
            continue

        # Fallback to scanning disk directories
        for h in HORIZONS:
            # 1. Pure Arctan Baseline
            arc_res = find_report_in_dirs(ds, f"h{h}_Pure_Arctan")
            arc_mse, arc_mae = arc_res if arc_res else (np.nan, np.nan)

            records.append({
                "dataset": ds,
                "horizon": h,
                "setting": "Pure Arctan (Baseline)",
                "loss": "ArctanLoss",
                "mse": arc_mse,
                "mae": arc_mae,
                "pct_delta_vs_arctan": 0.0,
            })

            # 2. Canonical ArctanDB
            canon_res = find_report_in_dirs(ds, f"h{h}_Canonical_ArctanDB")
            if canon_res:
                c_mse, c_mae = canon_res
                d_pct = ((c_mse - arc_mse) / arc_mse * 100.0) if not np.isnan(arc_mse) else np.nan
                records.append({
                    "dataset": ds,
                    "horizon": h,
                    "setting": "Canonical ArctanDB (α=0.08, β=0.50)",
                    "loss": "ArctanDBLoss",
                    "mse": c_mse,
                    "mae": c_mae,
                    "pct_delta_vs_arctan": d_pct,
                })

            # 3. Tuned Combos
            tuned_matches = sorted(
                glob.glob(str(RESULT_DIR / ds / f"h{h}_Tuned_Combo*"))
                + glob.glob(str(PROJECT_ROOT / "result" / "result" / "multi_horizon" / ds / f"h{h}_Tuned_Combo*"))
            )
            seen_combos = set()
            for t_dir in tuned_matches:
                t_name = Path(t_dir).name.replace(f"h{h}_", "")
                if t_name in seen_combos:
                    continue
                seen_combos.add(t_name)
                t_res = find_report_in_dirs(ds, f"h{h}_{t_name}")
                if t_res:
                    t_mse, t_mae = t_res
                    d_pct = ((t_mse - arc_mse) / arc_mse * 100.0) if (arc_mse is not None and not np.isnan(arc_mse)) else np.nan
                    # Format friendly setting name cleanly with regex
                    import re
                    m = re.match(r"Tuned_Combo_a([0-9.]+)_b([0-9.]+)", t_name)
                    if m:
                        friendly_name = f"Tuned ArctanDB (α={float(m.group(1)):.2f}, β={float(m.group(2)):.2f})"
                    else:
                        friendly_name = t_name
                    records.append({
                        "dataset": ds,
                        "horizon": h,
                        "setting": friendly_name,
                        "loss": "ArctanDBLoss",
                        "mse": t_mse,
                        "mae": t_mae,
                        "pct_delta_vs_arctan": d_pct,
                    })

    df = pd.DataFrame(records)
    return df


def plot_multi_horizon_comparison(df: pd.DataFrame):
    if df.empty or "mse" not in df.columns:
        print("[Warning] No data available to plot yet.")
        return

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 4, figsize=(21, 9.5), dpi=300)
    fig.patch.set_facecolor("#ffffff")

    dataset_titles = {
        "ETTh1": "ETTh1 (Hourly)",
        "ETTh2": "ETTh2 (Hourly)",
        "ETTm1": "ETTm1 (15-min)",
        "ETTm2": "ETTm2 (15-min)",
        "Weather": "Weather (10-min)",
        "Solar": "Solar Energy (10-min, 137 vars)",
        "Exchange": "Exchange Rate (Daily)",
        "ILI": "ILI Illness (Weekly)",
    }

    colors = {
        "Pure Arctan (Baseline)": "#D32F2F",
        "Canonical ArctanDB (α=0.08, β=0.50)": "#757575",
    }

    palette = ["#1565C0", "#00897B", "#7B1FA2", "#EF6C00"]
    markers_palette = ["o", "^", "D", "v"]

    # Designated primary optimal configuration per dataset (single tuned curve)
    BEST_TUNED_PER_DATASET = {
        "ETTh1": "Tuned ArctanDB (α=0.30, β=0.80)",
        "ETTh2": "Tuned ArctanDB (α=0.50, β=0.80)",
        "ETTm1": "Tuned ArctanDB (α=0.08, β=0.80)",
        "ETTm2": "Tuned ArctanDB (α=0.08, β=0.90)",
        "Weather": "Tuned ArctanDB (α=0.08, β=0.80)",
        "Solar": "Tuned ArctanDB (α=0.08, β=0.80)",
        "Exchange": "Tuned ArctanDB (α=0.08, β=0.80)",
        "ILI": "Tuned ArctanDB (α=0.20, β=0.80)",
    }

    for idx, ds in enumerate(DATASETS):
        ax = axes[idx // 4, idx % 4]
        ax.set_facecolor("#FAFAFA")
        sub = df[df["dataset"] == ds].dropna(subset=["mse"]).copy()

        if sub.empty:
            ax.text(0.5, 0.5, "Running in SLURM queue...", ha="center", va="center",
                    transform=ax.transAxes, color="#777777", fontsize=11, fontstyle="italic")
            ax.set_title(dataset_titles.get(ds, ds), fontsize=12, fontweight="bold", pad=12)
            ax.set_xlabel("Forecast Horizon H", fontsize=10.5, fontweight="semibold")
            if idx % 4 == 0:
                ax.set_ylabel("Normalized Test MSE (Lower is Better)", fontsize=11, fontweight="bold")
            ds_horizons = [24, 36, 48, 60] if ds == "ILI" else ([96, 192] if ds == "Solar" else HORIZONS)
            ax.set_xticks(ds_horizons)
            ax.grid(True, linestyle=":", alpha=0.6)
            continue

        # Keep ONLY: Pure Arctan Baseline, Canonical ArctanDB, and ONE single Best Tuned curve
        target_tuned = BEST_TUNED_PER_DATASET.get(ds, None)
        selected_settings = [
            s for s in sub["setting"].unique()
            if "Baseline" in s or "Canonical" in s or s == target_tuned
        ]
        selected_settings = sorted(selected_settings, key=lambda x: (
            0 if "Baseline" in x else (1 if "Canonical" in x else 2), x
        ))

        for s in selected_settings:
            s_sub = sub[sub["setting"] == s].sort_values("horizon")
            if "Baseline" in s:
                c = "#D32F2F"
                marker = "x"
                ls = "--"
                lw = 2.0
                display_label = "Pure Arctan (Baseline)"
            elif "Canonical" in s:
                c = "#757575"
                marker = "s"
                ls = ":"
                lw = 1.8
                display_label = "Canonical ArctanDB (α=0.08, β=0.50)"
            else:
                c = "#1565C0"
                marker = "o"
                ls = "-"
                lw = 2.5
                display_label = f"Optimal ArctanDB ({s.replace('Tuned ArctanDB ', '')})"

            ax.plot(s_sub["horizon"].values, s_sub["mse"].values, label=display_label, color=c, linestyle=ls,
                    marker=marker, linewidth=lw, markersize=7)

        ax.set_title(dataset_titles.get(ds, ds), fontsize=12, fontweight="bold", pad=12, color="#212121")
        ax.set_xlabel("Forecast Horizon H", fontsize=10.5, fontweight="semibold")
        if idx % 4 == 0:
            ax.set_ylabel("Normalized Test MSE (Lower is Better)", fontsize=11, fontweight="bold")
        ds_horizons = [24, 36, 48, 60] if ds == "ILI" else ([96, 192] if ds == "Solar" else HORIZONS)
        ax.set_xticks(ds_horizons)
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(fontsize=8.0, loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor="#DDDDDD")

    fig.suptitle("Multi-Horizon Generalization: Long-Term Forecasting Across Horizons H ∈ {96, 192, 336, 720}",
                 fontsize=14.0, fontweight="bold", color="#111111", y=0.995)
    plt.tight_layout()

    for fmt in ["png", "pdf"]:
        out_file = OUT_DIR / f"multi_horizon_mse_comparison.{fmt}"
        plt.savefig(out_file, bbox_inches="tight", dpi=300)
    print(f"[Done] Saved multi-horizon comparison plot: {OUT_DIR / 'multi_horizon_mse_comparison.png'}")

    artifact_dir = Path("/home/j/j_elbeti/.gemini/antigravity-cli/brain/ff49aa56-369d-4ca3-893f-837c5a15564f")
    if artifact_dir.exists():
        import shutil
        shutil.copy(OUT_DIR / "multi_horizon_mse_comparison.png", artifact_dir / "multi_horizon_mse_comparison.png")
        print(f"[Done] Copied to artifact directory: {artifact_dir / 'multi_horizon_mse_comparison.png'}")
    plt.close()


def main():
    print("=" * 80)
    print("=== Analyzing Multi-Horizon Experiment Results ===")
    print("=" * 80)
    df = collect_multi_horizon_data()
    if not df.empty:
        out_table = OUT_DIR / "multi_horizon_all_results.csv"
        df.to_csv(out_table, index=False)
        print(f"[Saved] Full table to {out_table}")
        plot_multi_horizon_comparison(df)
    else:
        print("[Info] Multi-horizon experiments are currently pending or running in SLURM queue.")


if __name__ == "__main__":
    main()

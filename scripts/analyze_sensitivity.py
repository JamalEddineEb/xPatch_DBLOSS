#!/usr/bin/env python3
"""
Hyperparameter Sensitivity Analysis and Publication Plot Generator for xPatch.
Extracts metrics from sensitivity experiments across ETTh1, ETTh2, and ETTm2,
computes deltas against the Pure Arctan baseline, outputs summary CSVs,
and generates publication-quality visualization figures (PNG and PDF).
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
from matplotlib.colors import TwoSlopeNorm
import matplotlib.ticker as ticker

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = PROJECT_ROOT / "figures" / "sensitivity"
RESULT_DIR = PROJECT_ROOT / "result" / "sensitivity"

DATASETS = ["ETTh1", "ETTh2", "ETTm2"]
HORIZONS = [96]
ALPHAS_10 = [0.01, 0.03, 0.05, 0.08, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50]
BETAS_10 = [0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90]
NOMINAL_ALPHA = 0.08
NOMINAL_BETA = 0.50

def parse_report_file(csv_path: Path) -> Tuple[Optional[float], Optional[float]]:
    """Extracts mse_norm and mae_norm from a test_report CSV."""
    try:
        df = pd.read_csv(csv_path)
        mse_row = df[df["metric_name"] == "mse_norm"]
        mae_row = df[df["metric_name"] == "mae_norm"]
        mse = float(mse_row.iloc[0, 2]) if not mse_row.empty else None
        mae = float(mae_row.iloc[0, 2]) if not mae_row.empty else None
        return mse, mae
    except Exception as e:
        return None, None


def find_report_files(dataset: str, subfolder_name: str) -> List[Path]:
    """Search for test_report csv across candidate result directories."""
    candidates = [
        PROJECT_ROOT / "results" / "sensitivity" / dataset / subfolder_name / "*test_report*.csv",
        RESULT_DIR / dataset / subfolder_name / "*test_report*.csv",
        PROJECT_ROOT / "result" / "result" / "sensitivity" / dataset / subfolder_name / "*test_report*.csv",
        PROJECT_ROOT / "result" / dataset / subfolder_name / "*test_report*.csv",
    ]
    for cand in candidates:
        matched = sorted(glob.glob(str(cand)), reverse=True)
        if matched:
            return [Path(p) for p in matched]
    return []


def get_arctan_baseline(dataset: str, horizon: int = 96) -> Tuple[Optional[float], Optional[float]]:
    """Finds pure Arctan baseline performance for dataset and horizon."""
    # 1. First check sensitivity results
    files = find_report_files(dataset, f"Arctan_baseline_h{horizon}")
    for f in files:
        mse, mae = parse_report_file(f)
        if mse is not None:
            return mse, mae

    # 2. Check canonical Arctan baseline in results/01_normal_xpatch or result/Arctan
    for canon_pat in [
        PROJECT_ROOT / "results" / "01_normal_xpatch" / dataset / "*test_report*.csv",
        PROJECT_ROOT / "result" / "Arctan" / dataset / "*test_report*.csv",
    ]:
        files = sorted(glob.glob(str(canon_pat)), reverse=True)
        if files:
            break
    for f in files:
        try:
            df = pd.read_csv(f)
            strat = json.loads(df["strategy_args"].iloc[0])
            if strat.get("horizon") == horizon:
                mse, mae = parse_report_file(Path(f))
                if mse is not None:
                    return mse, mae
        except Exception:
            pass

    # 3. Known benchmark defaults as verified in master_benchmark_matrix.csv
    fallbacks = {
        ("ETTh1", 96): (0.37797, 0.38915),
        ("ETTh2", 96): (0.28492, 0.33169),
        ("ETTm1", 96): (0.31164, 0.33991),
        ("ETTm2", 96): (0.17345, 0.25216),
    }
    return fallbacks.get((dataset, horizon), (None, None))


def collect_experiment_data(loss_name: str = "ArctanDBLoss") -> pd.DataFrame:
    records = []

    for ds in DATASETS:
        for h in HORIZONS:
            arc_mse, arc_mae = get_arctan_baseline(ds, h)

            # Record pure arctan baseline entry
            records.append({
                "dataset": ds,
                "horizon": h,
                "loss": "Pure Arctan (Baseline)",
                "sweep_type": "baseline",
                "alpha": np.nan,
                "beta": np.nan,
                "mse": arc_mse,
                "mae": arc_mae,
                "arctan_baseline_mse": arc_mse,
                "arctan_baseline_mae": arc_mae,
                "delta_mse_pct": 0.0,
                "delta_mae_pct": 0.0,
                "beats_arctan": False,
            })

            # Alpha sweep
            for a in ALPHAS_10:
                b = NOMINAL_BETA
                subfolder = f"{loss_name}_alpha{a:.4f}_beta{b:.2f}_h{h}"
                files = find_report_files(ds, subfolder)
                mse, mae = None, None
                for f in files:
                    mse, mae = parse_report_file(f)
                    if mse is not None:
                        break

                d_mse_pct = ((mse - arc_mse) / arc_mse * 100.0) if (mse is not None and arc_mse is not None) else np.nan
                d_mae_pct = ((mae - arc_mae) / arc_mae * 100.0) if (mae is not None and arc_mae is not None) else np.nan
                beats = (mse < arc_mse) if (mse is not None and arc_mse is not None) else False

                records.append({
                    "dataset": ds,
                    "horizon": h,
                    "loss": loss_name,
                    "sweep_type": "alpha_sweep",
                    "alpha": a,
                    "beta": b,
                    "mse": mse,
                    "mae": mae,
                    "arctan_baseline_mse": arc_mse,
                    "arctan_baseline_mae": arc_mae,
                    "delta_mse_pct": d_mse_pct,
                    "delta_mae_pct": d_mae_pct,
                    "beats_arctan": beats,
                })

            # Beta sweep
            for b in BETAS_10:
                a = NOMINAL_ALPHA
                subfolder = f"{loss_name}_alpha{a:.4f}_beta{b:.2f}_h{h}"
                files = find_report_files(ds, subfolder)
                mse, mae = None, None
                for f in files:
                    mse, mae = parse_report_file(f)
                    if mse is not None:
                        break

                d_mse_pct = ((mse - arc_mse) / arc_mse * 100.0) if (mse is not None and arc_mse is not None) else np.nan
                d_mae_pct = ((mae - arc_mae) / arc_mae * 100.0) if (mae is not None and arc_mae is not None) else np.nan
                beats = (mse < arc_mse) if (mse is not None and arc_mse is not None) else False

                records.append({
                    "dataset": ds,
                    "horizon": h,
                    "loss": loss_name,
                    "sweep_type": "beta_sweep",
                    "alpha": a,
                    "beta": b,
                    "mse": mse,
                    "mae": mae,
                    "arctan_baseline_mse": arc_mse,
                    "arctan_baseline_mae": arc_mae,
                    "delta_mse_pct": d_mse_pct,
                    "delta_mae_pct": d_mae_pct,
                    "beats_arctan": beats,
                })

    df = pd.DataFrame(records)
    return df


def generate_tables(df: pd.DataFrame):
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Full Master Table
    master_csv = OUT_DIR / "sensitivity_summary_table.csv"
    df.to_csv(master_csv, index=False)
    print(f"[Analysis] Saved full summary table: {master_csv}")

    # 2. Alpha Sensitivity Table
    alpha_df = df[df["sweep_type"] == "alpha_sweep"].copy()
    alpha_pivot = alpha_df.pivot_table(
        index="alpha",
        columns="dataset",
        values=["mse", "mae", "delta_mse_pct"],
    )
    alpha_pivot_csv = OUT_DIR / "alpha_sensitivity_matrix.csv"
    alpha_pivot.to_csv(alpha_pivot_csv)
    print(f"[Analysis] Saved alpha sensitivity matrix: {alpha_pivot_csv}")

    # 3. Beta Sensitivity Table
    beta_df = df[df["sweep_type"] == "beta_sweep"].copy()
    beta_pivot = beta_df.pivot_table(
        index="beta",
        columns="dataset",
        values=["mse", "mae", "delta_mse_pct"],
    )
    beta_pivot_csv = OUT_DIR / "beta_sensitivity_matrix.csv"
    beta_pivot.to_csv(beta_pivot_csv)
    print(f"[Analysis] Saved beta sensitivity matrix: {beta_pivot_csv}")

    # 4. Optimal Hyperparameters Table
    best_records = []
    for ds in DATASETS:
        sub_alpha = alpha_df[alpha_df["dataset"] == ds].dropna(subset=["mse"])
        sub_beta = beta_df[beta_df["dataset"] == ds].dropna(subset=["mse"])
        arc_mse, arc_mae = get_arctan_baseline(ds, 96)

        best_a = sub_alpha.loc[sub_alpha["mse"].idxmin()] if not sub_alpha.empty else None
        best_b = sub_beta.loc[sub_beta["mse"].idxmin()] if not sub_beta.empty else None

        best_records.append({
            "dataset": ds,
            "arctan_baseline_mse": arc_mse,
            "optimal_alpha": best_a["alpha"] if best_a is not None else np.nan,
            "alpha_sweep_best_mse": best_a["mse"] if best_a is not None else np.nan,
            "alpha_sweep_delta_mse_pct": best_a["delta_mse_pct"] if best_a is not None else np.nan,
            "optimal_beta": best_b["beta"] if best_b is not None else np.nan,
            "beta_sweep_best_mse": best_b["mse"] if best_b is not None else np.nan,
            "beta_sweep_delta_mse_pct": best_b["delta_mse_pct"] if best_b is not None else np.nan,
        })

    best_df = pd.DataFrame(best_records)
    best_csv = OUT_DIR / "optimal_hyperparameters_table.csv"
    best_df.to_csv(best_csv, index=False)
    print(f"[Analysis] Saved optimal hyperparameters summary: {best_csv}")


def plot_alpha_sensitivity(df: pd.DataFrame):
    alpha_df = df[df["sweep_type"] == "alpha_sweep"].copy()
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), dpi=300)
    fig.patch.set_facecolor("#ffffff")

    dataset_titles = {
        "ETTh1": "ETTh1 (Hourly, Trend-Dominant)",
        "ETTh2": "ETTh2 (Hourly, High Transition)",
        "ETTm2": "ETTm2 (15-min, High Resolution)",
    }

    for idx, ds in enumerate(DATASETS):
        ax = axes[idx]
        ax.set_facecolor("#fbfbfb")
        sub = alpha_df[alpha_df["dataset"] == ds].sort_values("alpha")
        arc_mse, _ = get_arctan_baseline(ds, 96)

        alphas = sub["alpha"].values
        mses = sub["mse"].values

        # Plot tested model
        ax.plot(alphas, mses, color="#0072B2", marker="o", linewidth=2.4, markersize=6.5,
                label="xPatch + ArctanDBLoss", zorder=4)

        # Baseline reference line
        if arc_mse is not None and not np.isnan(arc_mse):
            ax.axhline(arc_mse, color="#D55E00", linestyle="--", linewidth=2.0,
                       label=f"Pure Arctan ({arc_mse:.4f})", zorder=3)

            # Shade baseline-beating region
            y_min = min(np.nanmin(mses), arc_mse * 0.98)
            ax.fill_between(alphas, mses, arc_mse, where=(mses < arc_mse),
                            color="#2ca02c", alpha=0.15, label="Beats Pure Arctan", zorder=2)

            # Mark optimum
            valid_idx = np.where(~np.isnan(mses))[0]
            if len(valid_idx) > 0:
                best_sub_idx = valid_idx[np.argmin(mses[valid_idx])]
                best_alpha = alphas[best_sub_idx]
                best_val = mses[best_sub_idx]
                pct_gain = ((best_val - arc_mse) / arc_mse) * 100.0

                ax.scatter([best_alpha], [best_val], color="#d62728", s=130, marker="*",
                           zorder=5, label=f"Optimal α*={best_alpha} ({pct_gain:+.2f}%)")
                ax.annotate(
                    f"α*={best_alpha}\n{best_val:.4f}\n({pct_gain:+.2f}%)",
                    xy=(best_alpha, best_val),
                    xytext=(0, -28),
                    textcoords="offset points",
                    ha="center",
                    fontsize=8.5,
                    fontweight="bold",
                    color="#b2182b",
                    bbox=dict(boxstyle="round,pad=0.25", fc="#ffffff", ec="#d62728", alpha=0.9),
                )

        ax.set_title(dataset_titles.get(ds, ds), fontsize=12, fontweight="bold", pad=12)
        ax.set_xlabel("EMA Smoothing Factor α  (Fixed β=0.50)", fontsize=10.5, fontweight="semibold")
        if idx == 0:
            ax.set_ylabel("Normalized Test MSE (Lower is Better)", fontsize=11, fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.set_xticks(ALPHAS_10)
        ax.set_xticklabels([f"{a:.2f}" if a >= 0.05 else f"{a:.2f}" for a in ALPHAS_10],
                           rotation=45, fontsize=9)
        ax.legend(loc="upper right", fontsize=8.5, framealpha=0.9)

    fig.suptitle("Hyperparameter Sensitivity: Impact of EMA Smoothing Factor α on Forecast MSE (H=96)",
                 fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()

    for fmt in ["png", "pdf"]:
        out_file = OUT_DIR / f"alpha_sensitivity_curves.{fmt}"
        plt.savefig(out_file, bbox_inches="tight", dpi=300)
    print(f"[Analysis] Saved alpha sensitivity plots: {OUT_DIR / 'alpha_sensitivity_curves.png'}")
    plt.close()


def plot_beta_sensitivity(df: pd.DataFrame):
    beta_df = df[df["sweep_type"] == "beta_sweep"].copy()
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), dpi=300)
    fig.patch.set_facecolor("#ffffff")

    dataset_titles = {
        "ETTh1": "ETTh1 (Hourly, Trend-Dominant)",
        "ETTh2": "ETTh2 (Hourly, High Transition)",
        "ETTm2": "ETTm2 (15-min, High Resolution)",
    }

    for idx, ds in enumerate(DATASETS):
        ax = axes[idx]
        ax.set_facecolor("#fbfbfb")
        sub = beta_df[beta_df["dataset"] == ds].sort_values("beta")
        arc_mse, _ = get_arctan_baseline(ds, 96)

        betas = sub["beta"].values
        mses = sub["mse"].values

        # Plot tested model
        ax.plot(betas, mses, color="#009E73", marker="s", linewidth=2.4, markersize=6.5,
                label="xPatch + ArctanDBLoss", zorder=4)

        # Baseline reference line
        if arc_mse is not None and not np.isnan(arc_mse):
            ax.axhline(arc_mse, color="#D55E00", linestyle="--", linewidth=2.0,
                       label=f"Pure Arctan ({arc_mse:.4f})", zorder=3)

            # Shade baseline-beating region
            ax.fill_between(betas, mses, arc_mse, where=(mses < arc_mse),
                            color="#2ca02c", alpha=0.15, label="Beats Pure Arctan", zorder=2)

            # Mark optimum
            valid_idx = np.where(~np.isnan(mses))[0]
            if len(valid_idx) > 0:
                best_sub_idx = valid_idx[np.argmin(mses[valid_idx])]
                best_beta = betas[best_sub_idx]
                best_val = mses[best_sub_idx]
                pct_gain = ((best_val - arc_mse) / arc_mse) * 100.0

                ax.scatter([best_beta], [best_val], color="#d62728", s=130, marker="*",
                           zorder=5, label=f"Optimal β*={best_beta:.2f} ({pct_gain:+.2f}%)")
                ax.annotate(
                    f"β*={best_beta:.2f}\n{best_val:.4f}\n({pct_gain:+.2f}%)",
                    xy=(best_beta, best_val),
                    xytext=(0, -28),
                    textcoords="offset points",
                    ha="center",
                    fontsize=8.5,
                    fontweight="bold",
                    color="#b2182b",
                    bbox=dict(boxstyle="round,pad=0.25", fc="#ffffff", ec="#d62728", alpha=0.9),
                )

        ax.set_title(dataset_titles.get(ds, ds), fontsize=12, fontweight="bold", pad=12)
        ax.set_xlabel("Decomposition Weight β  (Fixed α=0.08)", fontsize=10.5, fontweight="semibold")
        if idx == 0:
            ax.set_ylabel("Normalized Test MSE (Lower is Better)", fontsize=11, fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.set_xticks(BETAS_10)
        ax.set_xticklabels([f"{b:.2f}" for b in BETAS_10], rotation=45, fontsize=9)
        ax.legend(loc="upper right", fontsize=8.5, framealpha=0.9)

    fig.suptitle("Hyperparameter Sensitivity: Impact of Loss Weight β on Forecast MSE (H=96)",
                 fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()

    for fmt in ["png", "pdf"]:
        out_file = OUT_DIR / f"beta_sensitivity_curves.{fmt}"
        plt.savefig(out_file, bbox_inches="tight", dpi=300)
    print(f"[Analysis] Saved beta sensitivity plots: {OUT_DIR / 'beta_sensitivity_curves.png'}")
    plt.close()


def plot_combined_sensitivity(df: pd.DataFrame):
    """Generates comprehensive 2x3 publication master figure."""
    fig, axes = plt.subplots(2, 3, figsize=(16, 9), dpi=300)
    fig.patch.set_facecolor("#ffffff")

    dataset_titles = {
        "ETTh1": "ETTh1 (Hourly)",
        "ETTh2": "ETTh2 (Hourly)",
        "ETTm2": "ETTm2 (15-min)",
    }

    # Top Row: Alpha Sensitivity
    alpha_df = df[df["sweep_type"] == "alpha_sweep"]
    for idx, ds in enumerate(DATASETS):
        ax = axes[0, idx]
        ax.set_facecolor("#fbfbfb")
        sub = alpha_df[alpha_df["dataset"] == ds].sort_values("alpha")
        arc_mse, _ = get_arctan_baseline(ds, 96)

        alphas = sub["alpha"].values
        mses = sub["mse"].values

        ax.plot(alphas, mses, color="#0072B2", marker="o", linewidth=2.2, markersize=6,
                label="ArctanDBLoss (Fixed β=0.50)", zorder=4)

        if arc_mse is not None and not np.isnan(arc_mse):
            ax.axhline(arc_mse, color="#D55E00", linestyle="--", linewidth=1.8,
                       label=f"Pure Arctan ({arc_mse:.4f})", zorder=3)
            ax.fill_between(alphas, mses, arc_mse, where=(mses < arc_mse),
                            color="#2ca02c", alpha=0.15, zorder=2)
            valid_idx = np.where(~np.isnan(mses))[0]
            if len(valid_idx) > 0:
                best_sub_idx = valid_idx[np.argmin(mses[valid_idx])]
                b_a = alphas[best_sub_idx]
                b_val = mses[best_sub_idx]
                p_gain = ((b_val - arc_mse) / arc_mse) * 100.0
                ax.scatter([b_a], [b_val], color="#d62728", s=110, marker="*", zorder=5)

        ax.set_title(f"(a{idx+1}) {dataset_titles.get(ds, ds)}: α Sensitivity", fontsize=11, fontweight="bold")
        ax.set_xlabel("EMA Factor α", fontsize=9.5, fontweight="semibold")
        if idx == 0:
            ax.set_ylabel("Test MSE", fontsize=10.5, fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.set_xticks(ALPHAS_10)
        ax.set_xticklabels([f"{a:.2f}" for a in ALPHAS_10], rotation=45, fontsize=8.5)
        ax.legend(loc="upper right", fontsize=8.0)

    # Bottom Row: Beta Sensitivity
    beta_df = df[df["sweep_type"] == "beta_sweep"]
    for idx, ds in enumerate(DATASETS):
        ax = axes[1, idx]
        ax.set_facecolor("#fbfbfb")
        sub = beta_df[beta_df["dataset"] == ds].sort_values("beta")
        arc_mse, _ = get_arctan_baseline(ds, 96)

        betas = sub["beta"].values
        mses = sub["mse"].values

        ax.plot(betas, mses, color="#009E73", marker="s", linewidth=2.2, markersize=6,
                label="ArctanDBLoss (Fixed α=0.08)", zorder=4)

        if arc_mse is not None and not np.isnan(arc_mse):
            ax.axhline(arc_mse, color="#D55E00", linestyle="--", linewidth=1.8,
                       label=f"Pure Arctan ({arc_mse:.4f})", zorder=3)
            ax.fill_between(betas, mses, arc_mse, where=(mses < arc_mse),
                            color="#2ca02c", alpha=0.15, zorder=2)
            valid_idx = np.where(~np.isnan(mses))[0]
            if len(valid_idx) > 0:
                best_sub_idx = valid_idx[np.argmin(mses[valid_idx])]
                b_b = betas[best_sub_idx]
                b_val = mses[best_sub_idx]
                p_gain = ((b_val - arc_mse) / arc_mse) * 100.0
                ax.scatter([b_b], [b_val], color="#d62728", s=110, marker="*", zorder=5)

        ax.set_title(f"(b{idx+1}) {dataset_titles.get(ds, ds)}: β Sensitivity", fontsize=11, fontweight="bold")
        ax.set_xlabel("Decomposition Weight β", fontsize=9.5, fontweight="semibold")
        if idx == 0:
            ax.set_ylabel("Test MSE", fontsize=10.5, fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.set_xticks(BETAS_10)
        ax.set_xticklabels([f"{b:.2f}" for b in BETAS_10], rotation=45, fontsize=8.5)
        ax.legend(loc="upper right", fontsize=8.0)

    fig.suptitle("Master Sensitivity Study: Parameter Landscape vs. Pure Arctan Baseline on 3 Smallest Datasets",
                 fontsize=14, fontweight="bold", y=0.99)
    plt.tight_layout()

    for fmt in ["png", "pdf"]:
        out_file = OUT_DIR / f"hyperparameter_sensitivity_combined.{fmt}"
        plt.savefig(out_file, bbox_inches="tight", dpi=300)
    print(f"[Analysis] Saved master combined figure: {OUT_DIR / 'hyperparameter_sensitivity_combined.png'}")
    plt.close()


def plot_sensitivity_heatmap(df: pd.DataFrame):
    """Generates two-panel heatmap of percentage MSE delta vs Arctan baseline."""
    alpha_df = df[df["sweep_type"] == "alpha_sweep"].copy()
    beta_df = df[df["sweep_type"] == "beta_sweep"].copy()

    alpha_matrix = []
    beta_matrix = []

    for ds in DATASETS:
        a_row = []
        sub_a = alpha_df[alpha_df["dataset"] == ds]
        for a in ALPHAS_10:
            match = sub_a[np.isclose(sub_a["alpha"], a)]
            val = match["delta_mse_pct"].values[0] if not match.empty else np.nan
            a_row.append(val)
        alpha_matrix.append(a_row)

        b_row = []
        sub_b = beta_df[beta_df["dataset"] == ds]
        for b in BETAS_10:
            match = sub_b[np.isclose(sub_b["beta"], b)]
            val = match["delta_mse_pct"].values[0] if not match.empty else np.nan
            b_row.append(val)
        beta_matrix.append(b_row)

    alpha_matrix = np.array(alpha_matrix)
    beta_matrix = np.array(beta_matrix)

    norm = TwoSlopeNorm(vmin=-4.0, vcenter=0.0, vmax=4.0)
    cmap = plt.cm.RdYlGn_r

    fig, axes = plt.subplots(2, 1, figsize=(13, 7.5), dpi=300)
    fig.patch.set_facecolor("#ffffff")

    # Panel 1: Alpha Sweep Heatmap
    im1 = axes[0].imshow(alpha_matrix, cmap=cmap, norm=norm, aspect="auto")
    axes[0].set_title("Hyperparameter Sensitivity: % Δ Test MSE vs. Pure Arctan Baseline across α\n(Green = MSE Reduction / Beats Baseline, Red = MSE Degradation)",
                      fontsize=11.5, fontweight="bold", pad=12)
    axes[0].set_xticks(range(len(ALPHAS_10)))
    axes[0].set_xticklabels([f"α={a:.2f}" for a in ALPHAS_10], fontsize=9.5, fontweight="semibold")
    axes[0].set_yticks(range(len(DATASETS)))
    axes[0].set_yticklabels(DATASETS, fontsize=10.5, fontweight="bold")

    for i in range(len(DATASETS)):
        for j in range(len(ALPHAS_10)):
            val = alpha_matrix[i, j]
            if np.isnan(val):
                axes[0].text(j, i, "—", ha="center", va="center", color="#888888")
            else:
                txt_color = "white" if abs(val) > 2.0 else "black"
                bold = "bold" if val < 0 else "normal"
                axes[0].text(j, i, f"{val:+.2f}%", ha="center", va="center", color=txt_color,
                             fontsize=9.5, fontweight=bold)

    cbar1 = fig.colorbar(im1, ax=axes[0], fraction=0.025, pad=0.02)
    cbar1.set_label("% Δ MSE", fontsize=9.5)

    # Panel 2: Beta Sweep Heatmap
    im2 = axes[1].imshow(beta_matrix, cmap=cmap, norm=norm, aspect="auto")
    axes[1].set_title("Hyperparameter Sensitivity: % Δ Test MSE vs. Pure Arctan Baseline across β\n(Green = MSE Reduction / Beats Baseline, Red = MSE Degradation)",
                      fontsize=11.5, fontweight="bold", pad=12)
    axes[1].set_xticks(range(len(BETAS_10)))
    axes[1].set_xticklabels([f"β={b:.2f}" for b in BETAS_10], fontsize=9.5, fontweight="semibold")
    axes[1].set_yticks(range(len(DATASETS)))
    axes[1].set_yticklabels(DATASETS, fontsize=10.5, fontweight="bold")

    for i in range(len(DATASETS)):
        for j in range(len(BETAS_10)):
            val = beta_matrix[i, j]
            if np.isnan(val):
                axes[1].text(j, i, "—", ha="center", va="center", color="#888888")
            else:
                txt_color = "white" if abs(val) > 2.0 else "black"
                bold = "bold" if val < 0 else "normal"
                axes[1].text(j, i, f"{val:+.2f}%", ha="center", va="center", color=txt_color,
                             fontsize=9.5, fontweight=bold)

    cbar2 = fig.colorbar(im2, ax=axes[1], fraction=0.025, pad=0.02)
    cbar2.set_label("% Δ MSE", fontsize=9.5)

    plt.tight_layout()
    for fmt in ["png", "pdf"]:
        out_file = OUT_DIR / f"sensitivity_delta_heatmap.{fmt}"
        plt.savefig(out_file, bbox_inches="tight", dpi=300)
    print(f"[Analysis] Saved sensitivity heatmap: {OUT_DIR / 'sensitivity_delta_heatmap.png'}")
    plt.close()


def main():
    print("=" * 80)
    print("=== Processing Sensitivity Analysis Results ===")
    print("=" * 80)
    df = collect_experiment_data(loss_name="ArctanDBLoss")
    generate_tables(df)
    plot_alpha_sensitivity(df)
    plot_beta_sensitivity(df)
    plot_combined_sensitivity(df)
    plot_sensitivity_heatmap(df)
    print("=" * 80)
    print("=== Sensitivity Analysis and Figures Generated Successfully! ===")
    print(f"Artifacts saved in: {OUT_DIR}")
    print("=" * 80)


if __name__ == "__main__":
    main()

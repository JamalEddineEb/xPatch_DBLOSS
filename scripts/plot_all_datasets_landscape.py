#!/usr/bin/env python3
"""
Plot 5: Master Cross-Dataset Landscape Figure (For All-Datasets Presentation Slide).
Visualizes the relative error reduction (% Δ Test MSE) of Tuned ArctanDB across all evaluated datasets:
- Physical / Environmental: Solar (-6.20%), ETTh1 (-2.43%), ETTh2 (-1.71%), ETTm2 (-1.08%), Weather (-1.04%)
- Macroeconomic: Exchange (-0.44% to -0.89%)
- Epidemiological Boundary: ILI (+2.43%)

Provides the complete cross-domain taxonomy for the presentation talk.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = PROJECT_ROOT / "figures" / "presentation"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Master benchmark comparison summary across all datasets (at baseline horizon H=96, or H=24 for ILI)
DATASET_SUMMARY = [
    {
        "dataset": "Solar Energy",
        "domain": "Physical / Photovoltaic",
        "freq": "10-min",
        "channels": 137,
        "delta_pct": -6.20,
        "base_mse": 0.23715,
        "tuned_mse": 0.22245,
        "optimal_config": "α*=0.08, β*=0.80",
        "regime": "Physical / Harmonic",
        "color": "#1E8449",  # Deep emerald green
    },
    {
        "dataset": "ETTh1",
        "domain": "Electric Transformer",
        "freq": "Hourly",
        "channels": 7,
        "delta_pct": -2.43,
        "base_mse": 0.38110,
        "tuned_mse": 0.37184,
        "optimal_config": "α*=0.20, β*=0.80",
        "regime": "Physical / Harmonic",
        "color": "#27AE60",  # Green
    },
    {
        "dataset": "ETTh2",
        "domain": "Electric Transformer",
        "freq": "Hourly",
        "channels": 7,
        "delta_pct": -1.71,
        "base_mse": 0.28677,
        "tuned_mse": 0.28187,
        "optimal_config": "α*=0.08, β*=0.80",
        "regime": "Physical / Harmonic",
        "color": "#2ECC71",  # Mint green
    },
    {
        "dataset": "ETTm2",
        "domain": "Electric Transformer",
        "freq": "15-min",
        "channels": 7,
        "delta_pct": -1.08,
        "base_mse": 0.17288,
        "tuned_mse": 0.17102,
        "optimal_config": "α*=0.08, β*=0.90",
        "regime": "Physical / Harmonic",
        "color": "#52BE80",  # Light green
    },
    {
        "dataset": "Weather",
        "domain": "Atmospheric Sensors",
        "freq": "10-min",
        "channels": 21,
        "delta_pct": -1.04,
        "base_mse": 0.16013,
        "tuned_mse": 0.15847,
        "optimal_config": "α*=0.08, β*=0.80",
        "regime": "Physical / Harmonic",
        "color": "#76D7C4",  # Cyan-green
    },
    {
        "dataset": "Exchange Rate",
        "domain": "Macroeconomic Rates",
        "freq": "Daily",
        "channels": 8,
        "delta_pct": -0.44,  # -0.89% at H=720
        "base_mse": 0.08326,
        "tuned_mse": 0.08290,
        "optimal_config": "α*=0.08, β*=0.80",
        "regime": "Macroeconomic",
        "color": "#3498DB",  # Blue
    },
    {
        "dataset": "ILI (Illness)",
        "domain": "CDC Epidemiology",
        "freq": "Weekly",
        "channels": 7,
        "delta_pct": +2.43,
        "base_mse": 1.94990,
        "tuned_mse": 1.99734,
        "optimal_config": "Baseline Wins",
        "regime": "Stochastic / Boundary",
        "color": "#E74C3C",  # Red (Boundary)
    },
]


def plot_cross_dataset_landscape():
    df = pd.DataFrame(DATASET_SUMMARY)
    
    fig, ax = plt.subplots(figsize=(14, 7.5), dpi=300)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#FAFAFA")

    y_pos = np.arange(len(df))
    bars = ax.barh(
        y_pos,
        df["delta_pct"],
        color=df["color"],
        edgecolor="#222222",
        linewidth=1.1,
        height=0.62,
        zorder=3,
    )

    # 0.0% Baseline reference line
    ax.axvline(0.0, color="#2C3E50", linestyle="--", linewidth=1.6, zorder=4)

    # Shaded background zones
    ax.axvspan(-7.5, 0.0, color="#E8F8F5", alpha=0.55, zorder=1)
    ax.axvspan(0.0, 3.5, color="#FDEDEC", alpha=0.55, zorder=1)

    # Annotate zones at the top
    ax.text(-3.75, len(df) - 0.45, "◄ OUTPERFORMS BASELINE (MSE Reduction)",
            ha="center", va="center", fontsize=10, fontweight="bold", color="#196F3D")
    ax.text(1.75, len(df) - 0.45, "DEGRADES (Overfitting Boundary) ►",
            ha="center", va="center", fontsize=10, fontweight="bold", color="#922B21")

    # Invert y-axis so top performer is at the top
    ax.invert_yaxis()

    # Y-axis labels with dataset and domain info
    y_labels = [
        f"{r['dataset']}  [{r['domain']} | {r['channels']} vars | {r['freq']}]"
        for _, r in df.iterrows()
    ]
    ax.set_yticks(y_pos)
    ax.set_yticklabels(y_labels, fontsize=10, fontweight="bold", color="#1B2631")

    # Bar annotations
    for idx, bar in enumerate(bars):
        row = df.iloc[idx]
        d_val = row["delta_pct"]
        cfg = row["optimal_config"]
        base_v = row["base_mse"]
        tuned_v = row["tuned_mse"]

        if d_val < 0:
            txt = f"  {d_val:.2f}%  (MSE: {base_v:.4f} → {tuned_v:.4f} | {cfg}) ★"
            ha = "left"
            x_coord = d_val - 0.05
            txt_color = "#0B5345" if d_val <= -2.0 else "#1B4F72"
            ax.text(
                0.08,
                bar.get_y() + bar.get_height() / 2.0,
                txt,
                ha="left",
                va="center",
                fontsize=9.0,
                fontweight="bold",
                color=txt_color,
                zorder=5,
            )
        else:
            txt = f"  +{d_val:.2f}%  (Baseline Wins | Non-Periodic Contagion)"
            ax.text(
                d_val + 0.08,
                bar.get_y() + bar.get_height() / 2.0,
                txt,
                ha="left",
                va="center",
                fontsize=9.0,
                fontweight="bold",
                color="#922B21",
                zorder=5,
            )

    ax.set_xlabel("% Δ Test MSE vs. Pure Arctan Baseline (Lower is Better)", fontsize=11, fontweight="bold", labelpad=10)
    ax.set_xlim(-7.5, 3.8)
    ax.grid(axis="x", linestyle=":", alpha=0.7, zorder=2)

    # Narrative callout boxes for presentation
    ax.text(
        -7.2, 0.0,
        "Solar Energy:\n- Massive -6.20% gain\n- Strong diurnal solar cycle\n- High channel profile (137)",
        fontsize=8.2, fontweight="medium", color="#145A32",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#E8F8F5", edgecolor="#A3E4D7", alpha=0.95),
        zorder=6,
    )

    ax.text(
        -7.2, 4.0,
        "Physical Systems (ETTh, ETTm, Weather):\n- Consistent -1.0% to -2.4% gains\n- Clear periodic oscillations\n- Requires heavy seasonal weight (β ≥ 0.80)",
        fontsize=8.2, fontweight="medium", color="#1B4F72",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#EBF5FB", edgecolor="#AED6F1", alpha=0.95),
        zorder=6,
    )

    ax.text(
        -7.2, 6.0,
        "ILI Epidemiological Boundary:\n- Short non-periodic series (966 pts)\n- Stochastic infection spikes\n- Forcing decomposition penalizes model",
        fontsize=8.2, fontweight="medium", color="#78281F",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#FDEDEC", edgecolor="#F5B7B1", alpha=0.95),
        zorder=6,
    )

    fig.suptitle(
        "Cross-Dataset Generalization: Relative Impact of Decomposition Loss Across Domains\n"
        "DBLoss Achieves Substantial Gains on Physical & Periodic Series; Accurately Identifies Stochastic Boundaries",
        fontsize=13.5,
        fontweight="bold",
        color="#0E1B2B",
        y=0.99,
    )
    plt.tight_layout()

    for fmt in ["png", "pdf"]:
        out_path = OUT_DIR / f"plot5_all_datasets_landscape.{fmt}"
        plt.savefig(out_path, bbox_inches="tight", dpi=300)
        print(f"[Done] Saved: {out_path}")

    # Copy to artifact directory
    artifact_dir = Path("/home/j/j_elbeti/.gemini/antigravity-cli/brain/ff49aa56-369d-4ca3-893f-837c5a15564f")
    if artifact_dir.exists():
        import shutil
        shutil.copy(OUT_DIR / "plot5_all_datasets_landscape.png", artifact_dir / "plot5_all_datasets_landscape.png")
        print(f"[Done] Copied to artifact directory: {artifact_dir / 'plot5_all_datasets_landscape.png'}")
    plt.close()


if __name__ == "__main__":
    plot_cross_dataset_landscape()

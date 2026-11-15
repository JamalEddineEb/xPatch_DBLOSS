#!/usr/bin/env python3
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

def main():
    betas = [0.50, 0.70, 0.80, 0.90]

    # ETTh1 H=96
    base_etth1_96 = 0.37797
    db_etth1_96 = [0.37434, 0.37391, 0.37476, 0.38366]
    adb_etth1_96 = [0.37377, 0.37735, 0.37707, 0.37879]

    # ETTh1 H=192
    base_etth1_192 = 0.40561
    db_etth1_192 = [0.40450, 0.45553, 0.41722, np.nan]
    adb_etth1_192 = [0.40224, 0.40911, 0.40895, 0.40982]

    # ETTh2 H=96
    base_etth2_96 = 0.28492
    db_etth2_96 = [0.28787, 0.28153, 0.28271, 0.28932]
    adb_etth2_96 = [0.28629, 0.28429, 0.28318, 0.28259]

    # ETTh2 H=192
    base_etth2_192 = 0.34584
    db_etth2_192 = [0.34808, 0.34448, 0.34361, 0.34613]
    adb_etth2_192 = [0.34821, 0.35038, 0.34246, 0.33509]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10), dpi=300)
    fig.suptitle("Test MSE vs. Beta on ETTh1 and ETTh2 (Horizons 96 & 192)\n[Demonstrating Dataset-Specific Variance Matching]", 
                 fontsize=14, fontweight="bold", y=0.98)

    configs = [
        (0, 0, "ETTh1 (H=96)", base_etth1_96, db_etth1_96, adb_etth1_96, "Optimal β* ≈ 0.70"),
        (0, 1, "ETTh2 (H=96)", base_etth2_96, db_etth2_96, adb_etth2_96, "Optimal β* ≈ 0.90"),
        (1, 0, "ETTh1 (H=192)", base_etth1_192, db_etth1_192, adb_etth1_192, "Optimal β* ≈ 0.50"),
        (1, 1, "ETTh2 (H=192)", base_etth2_192, db_etth2_192, adb_etth2_192, "Optimal β* ≈ 0.90 (-3.11%)"),
    ]

    for r, c, title, base, db, adb, opt_note in configs:
        ax = axes[r, c]
        ax.axhline(base, color="black", linestyle="--", linewidth=1.8, label=f"Pure Arctan Baseline ({base:.5f})")
        ax.plot(betas, db, marker="o", color="#d62728", linewidth=2.0, label="Orig DBLoss")
        ax.plot(betas, adb, marker="s", color="#2ca02c", linewidth=2.2, label="ArctanDBLoss")

        ax.set_title(f"{title} - {opt_note}", fontsize=11, fontweight="bold")
        ax.set_xlabel("Beta (Weight on Trend)", fontsize=10)
        ax.set_ylabel("Test Normalized MSE", fontsize=10)
        ax.set_xticks(betas)
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.legend(loc="upper left" if "ETTh2" in title else "upper right", fontsize=8.5)

    plt.tight_layout()
    out_file = Path("figures/etth1_vs_etth2_beta_spectrum.png")
    plt.savefig(out_file, dpi=300)
    print(f"Saved {out_file}")

if __name__ == "__main__":
    main()

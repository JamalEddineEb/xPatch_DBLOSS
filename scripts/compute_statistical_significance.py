#!/usr/bin/env python3
"""
Statistical Significance Analysis Suite for Decomposition Loss (DBLoss / ArctanDBLoss).
Conducts formal hypothesis testing comparing Decomposition Loss against Pure Arctan Baseline:
1. Paired Student's t-test (parametric mean comparison)
2. Wilcoxon signed-rank test (non-parametric, robust to heavy-tailed residuals and outliers)
3. Diebold-Mariano test with Harvey-Leybourne-Newbold (HLN) finite-sample correction
   (econometric benchmark accounting for serial correlation across forecast horizon H)
4. Binomial exact test for rolling window win-rates
5. Channel-level multivariate breakdown

Outputs:
- figures/statistical_significance/statistical_significance_summary.csv
- figures/statistical_significance/channel_statistical_significance.csv
- figures/statistical_significance/error_difference_distributions.png (and .pdf)
- figures/statistical_significance/channel_significance_forest_plot.png (and .pdf)
"""

from pathlib import Path
import sys
import tarfile
import json
import numpy as np
import pandas as pd
import scipy.stats as stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from ts_benchmark.analyze_results.load import _canonical, _decode

OUT_DIR = PROJECT_ROOT / "figures" / "statistical_significance"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CHANNEL_NAMES = ["HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL", "OT"]


def load_canonical_data(tar_path, h):
    """Loads ground truth and predictions from an evaluation tarball."""
    with tarfile.open(tar_path, "r:gz") as tar:
        m = [m for m in tar.getmembers() if m.name.endswith(".csv")][0]
        df = pd.read_csv(tar.extractfile(m), usecols=["actual_data", "inference_data"])
    act = _canonical(_decode(df["actual_data"].iloc[0]), h)
    pred = _canonical(_decode(df["inference_data"].iloc[0]), h)
    return act, pred


def compute_diebold_mariano(loss_diff, h):
    """
    Diebold-Mariano test with Harvey-Leybourne-Newbold (HLN) finite-sample correction.
    loss_diff: sequence of loss differences (Baseline_loss - Proposed_loss).
               Positive values indicate the Proposed model is superior.
    h: forecast horizon (truncation lag for Bartlett spectral kernel).
    """
    T = len(loss_diff)
    d = np.asarray(loss_diff, dtype=np.float64)
    d_mean = np.mean(d)

    # Autocovariance estimation with Bartlett kernel
    gamma_0 = np.var(d, ddof=0)
    gamma_sum = 0.0
    truncation_lag = min(h, max(1, T // 4))
    for k in range(1, truncation_lag):
        gamma_k = np.mean((d[k:] - d_mean) * (d[:-k] - d_mean))
        weight = 1.0 - (k / truncation_lag)
        gamma_sum += 2.0 * weight * gamma_k

    var_d = max(1e-12, (gamma_0 + gamma_sum) / T)
    dm_stat = d_mean / np.sqrt(var_d)

    # Harvey, Leybourne, Newbold (1997) finite-sample adjustment
    hln_factor = np.sqrt(max(1e-6, (T + 1 - 2 * h + (h * (h - 1)) / T) / T))
    hln_stat = dm_stat * hln_factor

    # Two-sided p-value from Student's t-distribution with T-1 degrees of freedom
    p_val = 2.0 * (1.0 - stats.t.cdf(np.abs(hln_stat), df=T - 1))
    return float(hln_stat), float(p_val)


def run_statistical_battery(mse_base, mse_prop, h):
    """
    Computes parametric and non-parametric statistical metrics on paired rolling window errors.
    """
    N = len(mse_base)
    d = mse_base - mse_prop
    mean_base = float(np.mean(mse_base))
    mean_prop = float(np.mean(mse_prop))
    mean_d = float(np.mean(d))
    pct_reduction = (mean_base - mean_prop) / mean_base * 100.0

    # 95% Confidence Interval for mean delta
    se_d = float(np.std(d, ddof=1) / np.sqrt(N))
    ci95_low = mean_d - 1.96 * se_d
    ci95_high = mean_d + 1.96 * se_d

    # Win rate and binomial exact test
    wins = int(np.sum(d > 0))
    win_rate = (wins / N) * 100.0
    binom_res = stats.binomtest(wins, N, p=0.5, alternative="greater")
    binom_p = float(binom_res.pvalue)

    # Paired Student's t-test
    t_res = stats.ttest_rel(mse_base, mse_prop)
    t_stat = float(t_res.statistic)
    t_pval = float(t_res.pvalue)

    # Wilcoxon signed-rank test
    w_res = stats.wilcoxon(mse_base, mse_prop)
    w_stat = float(w_res.statistic)
    w_pval = float(w_res.pvalue)

    # Diebold-Mariano test
    dm_stat, dm_pval = compute_diebold_mariano(d, h)

    def sig_symbol(p):
        if p < 0.001:
            return "***"
        elif p < 0.01:
            return "**"
        elif p < 0.05:
            return "*"
        else:
            return "ns"

    return {
        "N": N,
        "base_mse": mean_base,
        "prop_mse": mean_prop,
        "delta_mse": mean_d,
        "pct_reduction": pct_reduction,
        "ci95_low": ci95_low,
        "ci95_high": ci95_high,
        "win_rate": win_rate,
        "wins": wins,
        "binom_p": binom_p,
        "t_stat": t_stat,
        "t_pval": t_pval,
        "w_stat": w_stat,
        "w_pval": w_pval,
        "dm_stat": dm_stat,
        "dm_pval": dm_pval,
        "sig_t": sig_symbol(t_pval),
        "sig_w": sig_symbol(w_pval),
        "sig_dm": sig_symbol(dm_pval),
    }


def plot_error_difference_distributions(distribution_cases):
    """
    Plots a multi-panel distribution figure of window-level forecast error differentials.
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), dpi=300)
    fig.patch.set_facecolor("#ffffff")

    axes = axes.flatten()

    for idx, case in enumerate(distribution_cases):
        ax = axes[idx]
        d = case["diff"]
        stats_dict = case["stats"]
        title = case["title"]

        # Truncate extreme 1% outliers for clear visual density representation
        low_p, high_p = np.percentile(d, [1, 99])
        d_clipped = d[(d >= low_p) & (d <= high_p)]

        # Histogram
        n_bins = 60
        counts, bins, patches = ax.hist(
            d_clipped,
            bins=n_bins,
            density=True,
            alpha=0.45,
            color="#2b5c8f",
            edgecolor="#1e3f66",
            linewidth=0.6,
        )

        # Gaussian KDE
        kde = stats.gaussian_kde(d_clipped)
        x_grid = np.linspace(low_p, high_p, 400)
        kde_vals = kde(x_grid)
        ax.plot(x_grid, kde_vals, color="#1e3f66", linewidth=2.0, label="Error Diff KDE")

        # Color positive difference region (DBLoss beats baseline)
        ax.fill_between(
            x_grid[x_grid >= 0],
            0,
            kde_vals[x_grid >= 0],
            color="#27ae60",
            alpha=0.25,
            label="DBLoss Outperformance (ΔMSE > 0)",
        )

        # Reference line at zero
        ax.axvline(0.0, color="#c0392b", linestyle="--", linewidth=1.8, label="Zero Differential (Δ=0)")

        # Median marker
        med_d = np.median(d)
        ax.axvline(med_d, color="#27ae60", linestyle="-.", linewidth=1.8, label=f"Median Δ ({med_d:+.4f})")

        ax.set_title(title, fontsize=12, fontweight="bold", pad=8)
        ax.set_xlabel("Window Loss Differential $\Delta \mathrm{MSE}_k = \mathrm{MSE}_{\mathrm{Baseline}} - \mathrm{MSE}_{\mathrm{DBLoss}}$", fontsize=10)
        ax.set_ylabel("Probability Density", fontsize=10)
        ax.grid(True, linestyle=":", alpha=0.5, color="#d0d0d0")

        # Format stats annotation text box
        stat_text = (
            f"$N = {stats_dict['N']:,}$\n"
            f"Mean $\Delta\mathrm{{MSE}}: {stats_dict['delta_mse']:+.4f}$ ({stats_dict['pct_reduction']:+.2f}%)\n"
            f"Win Rate: {stats_dict['win_rate']:.1f}% ({stats_dict['wins']:,}/{stats_dict['N']:,})\n"
            f"Paired $t$-test: $t={stats_dict['t_stat']:+.2f}$ ($p={stats_dict['t_pval']:.2e}$) {stats_dict['sig_t']}\n"
            f"Wilcoxon: $W={stats_dict['w_stat']:.0f}$ ($p={stats_dict['w_pval']:.2e}$) {stats_dict['sig_w']}\n"
            f"Diebold-Mariano: $DM={stats_dict['dm_stat']:+.2f}$ ($p={stats_dict['dm_pval']:.2e}$) {stats_dict['sig_dm']}"
        )
        ax.text(
            0.03,
            0.96,
            stat_text,
            transform=ax.transAxes,
            fontsize=8.5,
            verticalalignment="top",
            bbox=dict(boxstyle="round,pad=0.5", facecolor="#ffffff", edgecolor="#cccccc", alpha=0.92),
            family="monospace",
        )

        if idx == 0:
            ax.legend(loc="upper right", fontsize=8, framealpha=0.9)

    plt.suptitle(
        "Empirical Loss Differential Distributions & Hypothesis Testing\n($\Delta\mathrm{MSE} > 0$ denotes Decomposition Loss superiority)",
        fontsize=14,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout()

    for fmt in ["png", "pdf"]:
        plt.savefig(OUT_DIR / f"error_difference_distributions.{fmt}", bbox_inches="tight", dpi=300)
    plt.close()
    print(f"[Done] Saved distribution figure to {OUT_DIR / 'error_difference_distributions.png'}")


def plot_channel_significance_forest(channel_results):
    """
    Generates a forest plot showing channel-level relative MSE reduction with 95% CIs.
    """
    df_ch = pd.DataFrame(channel_results)
    datasets = df_ch["dataset"].unique()

    fig, axes = plt.subplots(1, len(datasets), figsize=(6.5 * len(datasets), 5.5), dpi=300, sharey=True)
    if len(datasets) == 1:
        axes = [axes]
    fig.patch.set_facecolor("#ffffff")

    for ax, dname in zip(axes, datasets):
        sub = df_ch[df_ch["dataset"] == dname].copy().reset_index(drop=True)
        y_pos = np.arange(len(sub))

        # Calculate error bar distances
        x_err = [
            (sub["pct_reduction"] - sub["pct_ci_low"]).values,
            (sub["pct_ci_high"] - sub["pct_reduction"]).values,
        ]

        # Colors by significance
        colors = []
        for p in sub["w_pval"]:
            if p < 0.001:
                colors.append("#1b7837")  # dark green
            elif p < 0.05:
                colors.append("#5aae61")  # light green
            else:
                colors.append("#7f7f7f")  # grey

        ax.errorbar(
            sub["pct_reduction"].values,
            y_pos,
            xerr=x_err,
            fmt="o",
            color="#1e3f66",
            ecolor="#555555",
            elinewidth=1.6,
            capsize=4,
            markersize=7,
            zorder=3,
        )

        # Overlay colored marker
        ax.scatter(sub["pct_reduction"].values, y_pos, c=colors, s=65, zorder=4)

        # Zero reference line
        ax.axvline(0, color="#c0392b", linestyle="--", linewidth=1.5, alpha=0.8)

        # Channel labels
        ax.set_yticks(y_pos)
        ax.set_yticklabels([f"{r['channel_name']}" for _, r in sub.iterrows()], fontsize=10, fontweight="bold")
        ax.invert_yaxis()

        # Significance annotations
        for y, (_, r) in zip(y_pos, sub.iterrows()):
            sig_star = r["sig_w"]
            val_str = f"{r['pct_reduction']:+.2f}% ({sig_star})"
            offset = 0.2 if r["pct_reduction"] >= 0 else -0.2
            ha = "left" if r["pct_reduction"] >= 0 else "right"
            ax.text(r["pct_reduction"] + offset, y - 0.15, val_str, fontsize=8.5, ha=ha, fontweight="bold", color="#111111")

        ax.set_title(f"{dname} Channel-Level Impact", fontsize=12, fontweight="bold")
        ax.set_xlabel("Relative MSE Reduction (%) [95% CI]", fontsize=10)
        ax.grid(True, linestyle=":", alpha=0.5)

    plt.suptitle(
        "Multivariate Channel-by-Channel Statistical Significance (Wilcoxon Test)\nGreen = Statistically Significant ($p < 0.05$); Grey = Not Significant",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()

    for fmt in ["png", "pdf"]:
        plt.savefig(OUT_DIR / f"channel_significance_forest_plot.{fmt}", bbox_inches="tight", dpi=300)
    plt.close()
    print(f"[Done] Saved channel forest plot to {OUT_DIR / 'channel_significance_forest_plot.png'}")


def main():
    print("=" * 80)
    print("=== Formal Statistical Significance Testing for Decomposition Loss ===")
    print("=" * 80)

    summary_records = []
    distribution_cases = []
    channel_records = []

    # 1. Multi-Horizon Tests: Canonical ArctanDBLoss vs Pure Arctan Baseline
    datasets = ["ETTh1", "ETTh2", "ETTm1", "ETTm2"]
    horizons = [96, 192, 336, 720]

    for dname in datasets:
        arc_tars = sorted(Path("result/Arctan", dname).glob("*.tar.gz"), key=lambda x: x.stat().st_size)
        adb_tars = sorted(Path("result/ArctanDBLoss", dname).glob("*.tar.gz"), key=lambda x: x.stat().st_size)

        for h, p_arc, p_adb in zip(horizons, arc_tars, adb_tars):
            print(f"[Testing] {dname} H={h} (Canonical ArctanDBLoss vs Pure Arctan)...")
            act, p_base = load_canonical_data(p_arc, h)
            _, p_prop = load_canonical_data(p_adb, h)

            # Window-level MSE
            mse_base = np.mean((act - p_base) ** 2, axis=(1, 2))
            mse_prop = np.mean((act - p_prop) ** 2, axis=(1, 2))

            res = run_statistical_battery(mse_base, mse_prop, h)
            res.update({
                "dataset": dname,
                "horizon": h,
                "comparison": "Canonical ArctanDB (a=0.08, b=0.50) vs Pure Arctan",
                "loss_tested": "ArctanDBLoss",
            })
            summary_records.append(res)

            # Collect for distribution figure
            if (dname == "ETTh1" and h == 96) or (dname == "ETTh1" and h == 720) or (dname == "ETTm2" and h == 96):
                distribution_cases.append({
                    "title": f"{dname} (H={h}) - Canonical ArctanDB vs Pure Arctan",
                    "diff": mse_base - mse_prop,
                    "stats": res,
                })

            # Channel-level evaluation for H=96
            if h == 96 and dname in ["ETTh1", "ETTm2"]:
                for c_idx, c_name in enumerate(CHANNEL_NAMES):
                    ch_base = np.mean((act[:, :, c_idx] - p_base[:, :, c_idx]) ** 2, axis=1)
                    ch_prop = np.mean((act[:, :, c_idx] - p_prop[:, :, c_idx]) ** 2, axis=1)
                    ch_res = run_statistical_battery(ch_base, ch_prop, h)
                    # percentage CIs
                    b_mean = ch_res["base_mse"]
                    ch_records_payload = {
                        "dataset": f"{dname} (H=96)",
                        "channel_name": c_name,
                        "channel_idx": c_idx,
                        "base_mse": b_mean,
                        "prop_mse": ch_res["prop_mse"],
                        "pct_reduction": ch_res["pct_reduction"],
                        "pct_ci_low": (ch_res["ci95_low"] / b_mean) * 100.0,
                        "pct_ci_high": (ch_res["ci95_high"] / b_mean) * 100.0,
                        "win_rate": ch_res["win_rate"],
                        "t_stat": ch_res["t_stat"],
                        "t_pval": ch_res["t_pval"],
                        "w_stat": ch_res["w_stat"],
                        "w_pval": ch_res["w_pval"],
                        "dm_stat": ch_res["dm_stat"],
                        "dm_pval": ch_res["dm_pval"],
                        "sig_w": ch_res["sig_w"],
                    }
                    channel_records.append(ch_records_payload)

    # 2. Tuned ArctanDBLoss Evaluations (Optimal Beta=0.80)
    tuned_pairs = [
        ("ETTh2", 96, "result/Arctan/ETTh2/xPatch.1793994273.speed-25.encs.concordia.ca.597126.csv.tar.gz",
                      "result/ab/ArctanDBLoss_b0.80/ETTh2/xPatch.1794421819.speed-17.encs.concordia.ca.2483846.csv.tar.gz"),
        ("ETTh2", 192, "result/Arctan/ETTh2/xPatch.1793994328.speed-25.encs.concordia.ca.597560.csv.tar.gz",
                       "result/ab/ArctanDBLoss_b0.80/ETTh2/xPatch.1794422018.speed-17.encs.concordia.ca.2485239.csv.tar.gz"),
        ("ETTm2", 96, "result/Arctan/ETTm2/xPatch.1793996071.speed-25.encs.concordia.ca.608209.csv.tar.gz",
                      "result/ab/ArctanDBLoss_b0.80/ETTm2/xPatch.1794423083.speed-25.encs.concordia.ca.3634043.csv.tar.gz"),
        ("ETTh1", 96, "result/Arctan/ETTh1/xPatch.1793993972.speed-25.encs.concordia.ca.594582.csv.tar.gz",
                      "result/ab/ArctanDBLoss_b0.80/ETTh1/xPatch.1794421302.speed-17.encs.concordia.ca.2480721.csv.tar.gz"),
    ]

    for dname, h, p_arc, p_tuned in tuned_pairs:
        print(f"[Testing] {dname} H={h} (Tuned ArctanDB b=0.80 vs Pure Arctan)...")
        act, p_base = load_canonical_data(p_arc, h)
        _, p_prop = load_canonical_data(p_tuned, h)

        mse_base = np.mean((act - p_base) ** 2, axis=(1, 2))
        mse_prop = np.mean((act - p_prop) ** 2, axis=(1, 2))

        res = run_statistical_battery(mse_base, mse_prop, h)
        res.update({
            "dataset": dname,
            "horizon": h,
            "comparison": "Tuned ArctanDB (b=0.80) vs Pure Arctan",
            "loss_tested": "Tuned_ArctanDB_b0.80",
        })
        summary_records.append(res)

        if dname == "ETTh2" and h == 192:
            distribution_cases.append({
                "title": f"ETTh2 (H=192) - Tuned ArctanDB (b=0.80) vs Pure Arctan",
                "diff": mse_base - mse_prop,
                "stats": res,
            })

        if dname == "ETTh2" and h == 96:
            for c_idx, c_name in enumerate(CHANNEL_NAMES):
                ch_base = np.mean((act[:, :, c_idx] - p_base[:, :, c_idx]) ** 2, axis=1)
                ch_prop = np.mean((act[:, :, c_idx] - p_prop[:, :, c_idx]) ** 2, axis=1)
                ch_res = run_statistical_battery(ch_base, ch_prop, h)
                b_mean = ch_res["base_mse"]
                channel_records.append({
                    "dataset": "ETTh2 Tuned (H=96)",
                    "channel_name": c_name,
                    "channel_idx": c_idx,
                    "base_mse": b_mean,
                    "prop_mse": ch_res["prop_mse"],
                    "pct_reduction": ch_res["pct_reduction"],
                    "pct_ci_low": (ch_res["ci95_low"] / b_mean) * 100.0,
                    "pct_ci_high": (ch_res["ci95_high"] / b_mean) * 100.0,
                    "win_rate": ch_res["win_rate"],
                    "t_stat": ch_res["t_stat"],
                    "t_pval": ch_res["t_pval"],
                    "w_stat": ch_res["w_stat"],
                    "w_pval": ch_res["w_pval"],
                    "dm_stat": ch_res["dm_stat"],
                    "dm_pval": ch_res["dm_pval"],
                    "sig_w": ch_res["sig_w"],
                })

    # Save CSVs
    df_sum = pd.DataFrame(summary_records)
    cols_order = [
        "dataset", "horizon", "comparison", "N", "base_mse", "prop_mse",
        "delta_mse", "pct_reduction", "ci95_low", "ci95_high", "win_rate", "wins",
        "t_stat", "t_pval", "sig_t", "w_stat", "w_pval", "sig_w", "dm_stat", "dm_pval", "sig_dm"
    ]
    df_sum = df_sum[cols_order]
    out_csv = OUT_DIR / "statistical_significance_summary.csv"
    df_sum.to_csv(out_csv, index=False)
    print(f"[Done] Saved statistical significance summary table: {out_csv}")

    df_ch = pd.DataFrame(channel_records)
    out_ch_csv = OUT_DIR / "channel_statistical_significance.csv"
    df_ch.to_csv(out_ch_csv, index=False)
    print(f"[Done] Saved channel-level significance table: {out_ch_csv}")

    # Generate Figures
    if len(distribution_cases) == 4:
        plot_error_difference_distributions(distribution_cases)
    if len(channel_records) > 0:
        plot_channel_significance_forest(channel_records)

    print("\n[Complete] Statistical significance pipeline finished successfully.")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--plot-forest":
        df_ch = pd.read_csv(OUT_DIR / "channel_statistical_significance.csv")
        plot_channel_significance_forest(df_ch)
    else:
        main()

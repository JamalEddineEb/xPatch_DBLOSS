#!/usr/bin/env python3
"""Assess DBLoss and ArctanDBLoss from results/index.csv (design: experiments/specs.py).

    python scripts/index_results.py && python scripts/assess_losses.py
    python scripts/assess_losses.py --slides DIR    # slide-size versions of the figures only

Outputs (all numbers come from the index; nothing is typed in):
  results/assessment_summary.md            main table, ready to paste
  results/tables/assessment_per_seed.csv   every paired comparison, one row per seed
  results/tables/assessment_summary.csv    one row per dataset x horizon x comparison
  results/tables/assessment_beta.csv       % change per beta
  results/tables/assessment_mechanism.csv  % change in seasonal / trend validation error
  results/tables/reproduction_vs_xpatch_paper.csv  our ArctanLoss baseline vs the xPatch paper
  figures/result_change_vs_xpatch_loss.*   headline: % change in test MSE and MAE (beta = 0.5)
  figures/result_error_by_forecast_step.*  test MSE at each forecast step (saved-forecast runs, every seed)
  results/tables/error_by_step_segments.csv  % change over segments of the horizon, per seed
  figures/result_forecast_example.*        one real test window, chosen by rule
  figures/backup_beta_sensitivity.*        sensitivity to beta
  figures/backup_beta_choice_cost.*        best beta vs beta chosen on validation, both vs the baseline
  results/tables/beta_choice_cost.csv      the numbers behind it
  figures/result_decomposition_<ds>_H<h>.* one window and its trend / seasonal part (ETTm1 H96, ETTh2 H720)
  results/tables/decomposition_cases.csv   whole-test-set trend and seasonal errors behind it
  figures/result_level_shape.*             MSE split into level and shape parts; wins by true level change
  results/tables/level_shape*.csv          the numbers behind it (per setting, seed, loss; and per decile)
  results/tables/beta_selection.csv        validation and test MSE of every run on the beta grid

Beta selection uses validation MSE at the checkpoint epoch only. Test results
are never used to choose anything.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from results_lib import ALPHA_TEST, PROJECT_ROOT, Results, paired_test, pct  # noqa: E402
from experiments import specs  # noqa: E402
from experiments.specs import Run  # noqa: E402

FIG_DIR = PROJECT_ROOT / "figures"
TAB_DIR = PROJECT_ROOT / "results" / "tables"
C_BASE, C_SEL, C_FIX = "#666666", "#257de0", "#f47230"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
INK2 = "#666666"
SETTINGS = [(ds, h) for ds in specs.DATASETS for h in specs.HORIZONS]

plt.rcParams.update({
    "font.size": 9.5, "axes.titlesize": 10.5, "axes.titleweight": "bold",
    "axes.edgecolor": "#999999", "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": "#e6e6e6", "axes.axisbelow": True, "legend.frameon": False,
    "savefig.dpi": 300, "savefig.bbox": "tight",
})


def disp(loss):
    """Display name of a loss for figures and tables."""
    return specs.DISPLAY.get(loss, loss)


def setting_label(ds, h):
    """Row label for a dataset/horizon setting, e.g. 'ETTh1 H96'."""
    return f"{ds} H{h}"


# Set by --slides: larger text, no figure titles or footnotes (the slide carries them).
FOR_SLIDES = False


def suptitle(fig, text, y=1.02):
    """Figure title, left out in slide versions."""
    if not FOR_SLIDES:
        fig.suptitle(text, y=y)


def savefig(fig, name, note=None):
    """Save `fig` as PNG and PDF under figures/, with an optional footnote."""
    if note and not FOR_SLIDES:
        fig.text(0.01, -0.02, note, fontsize="small", color=INK2, ha="left", va="top")
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"{name}.{ext}")
    plt.close(fig)


def find(R, *a, **k):
    """Shortcut: R.find(Run(*args, **kwargs))."""
    return R.find(Run(*a, **k))


# ---------------------------------------------------------------------------
# Data collection
# ---------------------------------------------------------------------------

def collect(R: Results) -> pd.DataFrame:
    """One row per (setting, decomposed loss, seed): baseline, untuned (beta=0.5) and validation-selected results."""
    rows = []
    for ds, h in SETTINGS:
        for base, dec in specs.PAIRS:
            for seed in specs.SEEDS:
                b = find(R, ds, h, base, seed=seed)
                cands = [(beta, find(R, ds, h, dec, beta, seed=seed, need_validation=True))
                         for beta in specs.BETAS]
                cands = [(beta, r) for beta, r in cands if r is not None]
                row = {"dataset": ds, "horizon": h, "baseline": base, "decomposed": dec, "seed": seed,
                       "base_mse": np.nan if b is None else b.mse_norm,
                       "base_mae": np.nan if b is None else b.mae_norm}
                fixed = dict(cands).get(specs.DEFAULT_BETA)
                row["fixed_mse"] = np.nan if fixed is None else fixed.mse_norm
                row["fixed_mae"] = np.nan if fixed is None else fixed.mae_norm
                if len(cands) == len(specs.BETAS):          # select only when the full grid exists
                    sel_beta, sel = min(cands, key=lambda c: c[1].val_mse_ckpt)
                    row.update(selected_beta=sel_beta, selected_mse=sel.mse_norm, selected_mae=sel.mae_norm,
                               test_best_beta=min(cands, key=lambda c: c[1].mse_norm)[0])
                else:
                    row.update(selected_beta=np.nan, selected_mse=np.nan, selected_mae=np.nan,
                               test_best_beta=np.nan)
                for k in ("fixed", "selected"):
                    row[f"{k}_pct_mse"] = pct(row[f"{k}_mse"], row["base_mse"])
                    row[f"{k}_pct_mae"] = pct(row[f"{k}_mae"], row["base_mae"])
                rows.append(row)
    R.report_missing("main comparison")
    return pd.DataFrame(rows)


def test_cols(prefix: str, d) -> dict:
    """Paired t-test on per-seed % changes d (see results_lib.paired_test), as prefixed columns."""
    r = paired_test(d)
    return {f"{prefix}_ci_lo": r["ci_lo"], f"{prefix}_ci_hi": r["ci_hi"], f"{prefix}_t": r["t"],
            f"{prefix}_p": r["p"], f"{prefix}_verdict": r["verdict"]}


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate the per-seed rows into one row per setting and comparison, with seed noise and verdicts."""
    rows = []
    for (ds, h, base, dec), g in df.groupby(["dataset", "horizon", "baseline", "decomposed"], sort=False):
        # seed noise: relative std of the baseline's own test MSE across seeds
        noise = g.base_mse.std(ddof=1) / g.base_mse.mean() * 100 if g.base_mse.notna().sum() > 1 else np.nan
        row = {"dataset": ds, "horizon": h, "comparison": f"{disp(dec)} vs {disp(base)}",
               "baseline_mse_mean": g.base_mse.mean(), "seed_noise_pct": noise}
        for k in ("selected", "fixed"):
            d = g[f"{k}_pct_mse"]
            row[f"{k}_pct_mse_mean"] = d.mean()
            row[f"{k}_pct_mse_sd"] = d.std(ddof=1)
            row.update(test_cols(f"{k}_pct_mse", d.values))
            row[f"{k}_seeds_better"] = f"{int((d < 0).sum())}/{int(d.notna().sum())}"
            row[f"{k}_pct_mae_mean"] = g[f"{k}_pct_mae"].mean()
            row.update(test_cols(f"{k}_pct_mae", g[f"{k}_pct_mae"].values))
            row[f"{k}_verdict"] = row[f"{k}_pct_mse_verdict"]          # the verdict is on MSE
        row["selected_betas"] = ",".join("-" if pd.isna(b) else f"{b:.1f}" for b in g.selected_beta)
        row["val_picked_test_best"] = f"{int((g.selected_beta == g.test_best_beta).sum())}/" \
                                      f"{int(g.selected_beta.notna().sum())}"
        rows.append(row)
    return pd.DataFrame(rows)


def reference_rows(R: Results) -> pd.DataFrame:
    """Reference losses (e.g. MSE) vs the baseline; no beta, so tuned == untuned."""
    rows = []
    for ds, h in SETTINGS:
        b = np.array([R.mse(Run(ds, h, specs.BASELINE, seed=s)) for s in specs.SEEDS])
        noise = np.nanstd(b, ddof=1) / np.nanmean(b) * 100 if np.isfinite(b).sum() > 1 else np.nan
        for ref in specs.REFERENCE_LOSSES:
            d = pd.Series([pct(R.mse(Run(ds, h, ref, seed=s)), bb) for s, bb in zip(specs.SEEDS, b)])
            row = {"dataset": ds, "horizon": h, "comparison": f"{ref} vs {specs.BASELINE} (reference)",
                   "baseline_mse_mean": np.nanmean(b), "seed_noise_pct": noise}
            for k in ("selected", "fixed"):
                row.update({f"{k}_pct_mse_mean": d.mean(), f"{k}_pct_mse_sd": d.std(ddof=1),
                            f"{k}_seeds_better": f"{int((d < 0).sum())}/{int(d.notna().sum())}",
                            **test_cols(f"{k}_pct_mse", d.values)})
                row[f"{k}_verdict"] = row[f"{k}_pct_mse_verdict"]
            row.update(selected_betas="n/a", val_picked_test_best="n/a")
            rows.append(row)
    R.missing = []
    return pd.DataFrame(rows)


def paired_pct(R, ds, h, base, dec_kwargs):
    """Per-seed % change in test MSE of the run described by `dec_kwargs` vs the baseline loss."""
    d = []
    for s in specs.SEEDS:
        b = R.mse(Run(ds, h, base, seed=s))
        v = R.mse(Run(ds, h, seed=s, **dec_kwargs))
        d.append(pct(v, b))
    R.missing = []
    return np.array(d, dtype=float)


def sweep_table(R: Results, param: str) -> pd.DataFrame:
    """Mean/sd over seeds of the % change vs the baseline for each beta."""
    rows = []
    values = specs.BETAS
    for ds, h in SETTINGS:
        for base, dec in specs.PAIRS:
            for v in values:
                d = paired_pct(R, ds, h, base, dict(loss=dec, beta=v))
                n = int(np.isfinite(d).sum())
                rows.append({"dataset": ds, "horizon": h, "loss": dec, param: v,
                             "pct_mse_mean": np.nanmean(d) if n else np.nan,
                             "pct_mse_sd": np.nanstd(d, ddof=1) if n > 1 else np.nan, "n_seeds": n})
    return pd.DataFrame(rows)


def selection_table(R: Results) -> pd.DataFrame:
    """Validation and test MSE of every decomposed run on the beta grid, one row per (setting, loss, seed, beta)."""
    rows = []
    for ds, h in SETTINGS:
        for _, dec in specs.PAIRS:
            for s in specs.SEEDS:
                for beta in specs.BETAS:
                    r = find(R, ds, h, dec, beta, seed=s, need_validation=True)
                    if r is not None:
                        rows.append({"dataset": ds, "horizon": h, "loss": dec, "seed": s, "beta": beta,
                                     "val_mse": r.val_mse_ckpt, "test_mse": r.mse_norm})
    return pd.DataFrame(rows)


def mechanism_table(R: Results) -> pd.DataFrame:
    """% change in validation seasonal / trend MAE (decomposed at beta=0.5 vs its baseline)."""
    rows = []
    for ds, h in SETTINGS:
        for base, dec in specs.PAIRS:
            for s in specs.SEEDS:
                b = R.find(Run(ds, h, base, seed=s, need_validation=True))
                d = R.find(Run(ds, h, dec, specs.DEFAULT_BETA, seed=s, need_validation=True))
                if b is None or d is None:
                    continue
                for comp in ("season", "trend"):
                    rows.append({"dataset": ds, "horizon": h, "comparison": f"{disp(dec)} vs {disp(base)}", "seed": s,
                                 "component": comp,
                                 "pct_err_change": pct(d[f"val_{comp}_mae_ckpt"], b[f"val_{comp}_mae_ckpt"])})
    R.missing = []
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def fig_sweep(tab: pd.DataFrame, param: str, name: str, title: str, xlabel: str):
    """Heatmap of the mean % change in test MSE vs the baseline: settings x beta, one panel per loss.

    Colours are clipped at +/-CLIP % so small differences stay visible; every cell
    is labelled with its actual value.
    """
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
    CLIP = 5.0
    cmap = LinearSegmentedColormap.from_list("better_worse", [SERIES[0], "#ffffff", SERIES[1]])
    norm = TwoSlopeNorm(vmin=-CLIP, vcenter=0, vmax=CLIP)
    values = sorted(tab[param].unique())
    rows = [setting_label(ds, h) for ds, h in SETTINGS]
    fig, axes = plt.subplots(1, len(specs.PAIRS), figsize=(13, 7.5) if FOR_SLIDES else (8, 4.6), sharey=True)
    for ax, (base, dec) in zip(axes, specs.PAIRS):
        g = tab[tab.loss == dec]
        m = np.array([[g[(g.dataset == ds) & (g.horizon == h) & (g[param] == v)].pct_mse_mean.mean()
                       for v in values] for ds, h in SETTINGS])
        ax.imshow(np.clip(m, -CLIP, CLIP), cmap=cmap, norm=norm, aspect="auto")
        for i in range(m.shape[0]):
            for j in range(m.shape[1]):
                v = m[i, j]
                ax.text(j, i, "" if np.isnan(v) else f"{v:+.1f}", ha="center", va="center",
                        color="white" if abs(v) > 0.7 * CLIP else "#222222",
                        fontweight="bold" if abs(v) > 0.7 * CLIP else "normal")
        ax.set_xticks(range(len(values)), [f"{v:g}" for v in values])
        ax.set_yticks(range(len(rows)), rows)
        ax.set_xlabel(xlabel)
        ax.set_title(disp(dec))
        ax.grid(False)
        ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
        # separate datasets
        for k in range(len(specs.HORIZONS), len(rows), len(specs.HORIZONS)):
            ax.axhline(k - 0.5, color="white", lw=4)
    suptitle(fig, title, y=1.02)
    fig.tight_layout()
    savefig(fig, name, note=f"% change in test MSE vs {disp(specs.PAIRS[0][0])}, mean of {len(specs.SEEDS)} seeds; "
                            f"blue = better, orange = worse (colour clipped at ±{CLIP:g}%).")


def beta_cost_table(sel: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    """Per setting and seed (DBLoss): % change in test MSE vs the baseline, for the best beta on test
    and for the beta chosen on validation."""
    base = (df[df.decomposed == "DBLoss"].drop_duplicates(["dataset", "horizon", "seed"])
            .set_index(["dataset", "horizon", "seed"]).base_mse)
    rows = []
    for (ds, h, seed), g in sel[sel.loss == "DBLoss"].groupby(["dataset", "horizon", "seed"]):
        pick, best = g.loc[g.val_mse.idxmin()], g.loc[g.test_mse.idxmin()]
        b = base[(ds, h, seed)]
        rows.append({"dataset": ds, "horizon": h, "seed": seed, "chosen_beta": pick.beta, "best_beta": best.beta,
                     "best_pct_mse": pct(best.test_mse, b), "chosen_pct_mse": pct(pick.test_mse, b),
                     "cost_pct": pct(pick.test_mse, best.test_mse)})
    return pd.DataFrame(rows)


def fig_beta_cost(sel: pd.DataFrame, df: pd.DataFrame, summ: pd.DataFrame):
    """Best beta on test vs beta chosen on validation, both as % change vs the baseline, against the seed noise."""
    cost = beta_cost_table(sel, df)
    cost.to_csv(TAB_DIR / "beta_choice_cost.csv", index=False)
    noise = summ.drop_duplicates(["dataset", "horizon"]).set_index(["dataset", "horizon"]).seed_noise_pct
    fig, ax = plt.subplots(figsize=(14, 7) if FOR_SLIDES else (7.5, 0.42 * len(SETTINGS) + 1.4))
    for i, (ds, h) in enumerate(SETTINGS):
        thr = 2 * noise.get((ds, h), np.nan)
        ax.barh(i, 2 * thr, left=-thr, height=0.62, color="#e6e6e6", zorder=1,
                label="within 2× seed noise of the baseline (for scale)" if i == 0 else None)
        g = cost[(cost.dataset == ds) & (cost.horizon == h)]
        best, chosen = g.best_pct_mse.mean(), g.chosen_pct_mse.mean()
        ax.plot(g.best_pct_mse, [i - 0.12] * len(g), "o", ms=4, mfc="none", mec=INK2, alpha=0.5, zorder=2)
        ax.plot(g.chosen_pct_mse, [i + 0.12] * len(g), "o", ms=4, color=C_SEL, alpha=0.4, zorder=2)
        ax.plot([best, chosen], [i, i], color=INK2, lw=1.5, zorder=3)
        ax.plot(best, i, "o", ms=9, mfc="white", mec=INK2, mew=2, zorder=4,
                label="best β on test (mean of seeds)" if i == 0 else None)
        ax.plot(chosen, i, "o", ms=9, color=C_SEL, mec="white", mew=1, zorder=5,
                label="β chosen on validation (mean of seeds)" if i == 0 else None)
    ax.axvline(0, color="#191919", lw=1, zorder=2)
    ax.set_yticks(range(len(SETTINGS)), [setting_label(*s_) for s_ in SETTINGS])
    ax.invert_yaxis()
    ax.set_xlabel(f"% change in test MSE vs {disp(specs.BASELINE)} (below 0 = better)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize="small", frameon=False)
    suptitle(fig, f"Best β vs β chosen on validation, relative to {disp(specs.BASELINE)} (DBLoss)", y=1.1)
    fig.tight_layout()
    savefig(fig, "backup_beta_choice_cost",
            f"Large markers: mean over seeds; small: each seed. β ∈ {{{', '.join(f'{b:g}' for b in specs.BETAS)}}}; "
            f"the best β is picked per seed on test (not available in practice). "
            f"ArctanDBLoss chooses the same β in nearly every case.")


def write_markdown(summ: pd.DataFrame):
    """Write results/assessment_summary.md from the summary table; returns the columns used."""
    cols = ["dataset", "horizon", "comparison", "seed_noise_pct",
            "selected_pct_mse_mean", "selected_pct_mse_ci_lo", "selected_pct_mse_ci_hi", "selected_pct_mse_p",
            "selected_seeds_better", "selected_verdict",
            "selected_pct_mae_mean", "selected_pct_mae_ci_lo", "selected_pct_mae_ci_hi",
            "fixed_pct_mse_mean", "fixed_pct_mse_ci_lo", "fixed_pct_mse_ci_hi", "fixed_pct_mse_p",
            "fixed_seeds_better", "fixed_verdict",
            "fixed_pct_mae_mean", "fixed_pct_mae_ci_lo", "fixed_pct_mae_ci_hi",
            "selected_betas", "val_picked_test_best"]
    md = summ[cols].copy()
    for c in md.columns:
        if md[c].dtype.kind == "f":
            md[c] = md[c].map(lambda v: "" if pd.isna(v) else (f"{v:.3f}" if c.endswith("_p") else
                              f"{v:+.2f}" if ("mean" in c or "_ci_" in c) else f"{v:.2f}"))
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(v) for v in r) + " |" for r in md.itertuples(index=False)]
    (PROJECT_ROOT / "results" / "assessment_summary.md").write_text(
        f"% change in test MSE vs the baseline loss (negative = decomposed loss better), {len(specs.SEEDS)} seeds. "
        "`ci_lo`/`ci_hi`: 95% interval of the mean change; `p`: two-sided paired t-test on the per-seed "
        f"% changes ({len(specs.SEEDS) - 1} degrees of freedom). A verdict is 'better'/'worse' if p < "
        f"{ALPHA_TEST}. `seed_noise_pct` = relative std of the baseline across seeds (for scale only).\n\n" + "\n".join(lines) + "\n")
    return cols


# ---------------------------------------------------------------------------
# Presentation figures
# ---------------------------------------------------------------------------

LOSS_COLOR = {"DBLoss": "#f47230", "ArctanDBLoss": "#257de0", "ArctanLoss": "#666666"}


def fig_headline(df: pd.DataFrame):
    """% change in test MSE and MAE vs ArctanLoss, beta = 0.5: mean over seeds and its 95% interval."""
    labels = [setting_label(*s) for s in SETTINGS]
    fig, axes = plt.subplots(1, 2, figsize=(16, 7.4) if FOR_SLIDES
                             else (11, 0.55 * len(SETTINGS) + 1.6), sharey=True)
    for ax, metric in zip(axes, ["mse", "mae"]):
        lim = 0.0
        for j, dec in enumerate(specs.DECOMPOSED_LOSSES):
            off = (j - 0.5) * 0.28
            g = df[df.decomposed == dec]
            for i, (ds, h) in enumerate(SETTINGS):
                v = g[(g.dataset == ds) & (g.horizon == h)][f"fixed_pct_{metric}"].dropna()
                if v.empty:
                    continue
                t = paired_test(v.values)
                ax.plot([t["ci_lo"], t["ci_hi"]], [i + off, i + off], color=LOSS_COLOR[dec], lw=2, alpha=0.55)
                ax.plot(v.mean(), i + off, "o", color=LOSS_COLOR[dec], ms=8, mec="white",
                        label=disp(dec) if i == 0 else None)
                ax.annotate(f"{v.mean():+.1f}%", (t["ci_hi"], i + off), xytext=(5, 0), textcoords="offset points",
                            ha="left", va="center", fontsize="small", color="#191919")
                lim = max(lim, abs(t["ci_lo"]), abs(t["ci_hi"]))
        ax.axvline(0, color=C_BASE, lw=1.2)
        ax.set_xlim(-lim * 1.3 - 0.2, lim * 1.5 + 0.6)
        ax.set_yticks(range(len(SETTINGS)), labels)
        ax.grid(axis="y", visible=False)
        ax.set_title(f"Test {metric.upper()}")
        ax.set_xlabel("% change (left = better)" if FOR_SLIDES else f"% change vs {specs.BASELINE} (left = better)")
    axes[0].invert_yaxis()   # shared y-axis: invert once
    if FOR_SLIDES:
        h, l = axes[0].get_legend_handles_labels()
        fig.legend(h, l, loc="upper center", ncol=len(l), bbox_to_anchor=(0.5, 1.06), fontsize="medium")
    else:
        axes[0].legend(loc="lower left", fontsize="medium")
    suptitle(fig, f"Replacing xPatch's loss: change in test error (β = {specs.DEFAULT_BETA}, no tuning)")
    fig.tight_layout()
    savefig(fig, "result_change_vs_xpatch_loss",
            f"Dot: mean of {len(specs.SEEDS)} seeds; line: 95% interval of the mean (paired t). α = {specs.ALPHA}.")


def load_predictions(path: Path, horizon: int):
    """Return (actual, predicted) arrays [windows, horizon, channels] from an archive saved with predictions."""
    import base64
    import csv
    import io
    import pickle
    import tarfile

    def dec(cell):
        """Decode one base64-pickled array from the archive."""
        a = np.asarray(pickle.loads(base64.b64decode(cell)), dtype=np.float32)
        a = a[0] if a.ndim == 4 and a.shape[0] == 1 else a
        if a.ndim != 3 or a.shape[1] != horizon:
            raise ValueError(f"unexpected prediction shape {a.shape} in {path}")
        return a

    # The archive holds a one-row CSV whose cells are base64 pickles (~0.9 GB for ETTm1 H720);
    # pandas cannot parse cells that large, so read it with the csv module and decode one cell at a time.
    csv.field_size_limit(sys.maxsize)
    with tarfile.open(path, "r:gz") as tar:
        m = tar.next()
        while not m.name.endswith(".csv"):
            m = tar.next()
        reader = csv.reader(io.TextIOWrapper(tar.extractfile(m), encoding="utf-8", newline=""))
        header = next(reader)
        row = next(reader)
    i_act, i_pred = header.index("actual_data"), header.index("inference_data")
    act = dec(row[i_act])
    row[i_act] = None
    pred = dec(row[i_pred])
    return act, pred


def check_pred_beta(df: pd.DataFrame):
    """Warn if specs.PRED_BETA is neither the default beta nor the validation-selected beta of the saved-forecast run."""
    g = df[(df.dataset == specs.PRED_DATASET) & (df.horizon == specs.PRED_HORIZON) & (df.seed == specs.PRED_SEED)]
    for r in g.itertuples():
        if np.isclose(specs.PRED_BETA, specs.DEFAULT_BETA):
            return
        if pd.notna(r.selected_beta) and not np.isclose(r.selected_beta, specs.PRED_BETA):
            print(f"  WARNING: {r.decomposed} selected beta {r.selected_beta:g} != specs.PRED_BETA {specs.PRED_BETA:g}")


def pred_beta_label() -> str:
    """'0.5 (default, no tuning)' or '0.8 (selected on validation)' for the saved-forecast runs."""
    how = "default, no tuning" if np.isclose(specs.PRED_BETA, specs.DEFAULT_BETA) else "selected on validation"
    return f"{specs.PRED_BETA:g} ({how})"


def eval_scale(dataset: str) -> np.ndarray:
    """Per-channel standard deviation used by TFB's normalized metrics (mse_norm, mae_norm).

    TFB fits its metric scaler on the training part of the series: the first train_ratio_in_tv of the
    first tv_ratio of the series' length (lengths from FORECAST_META.csv, ratios from the config).
    Dividing errors by these values reproduces the benchmark's MSE exactly."""
    import json
    from ts_benchmark.data.utils import read_data
    data_dir = PROJECT_ROOT / "dataset" / "forecasting"
    cfg = json.loads((PROJECT_ROOT / "config" / "rolling_forecast_config.json").read_text())
    args = cfg["evaluation_config"]["strategy_args"]
    name = f"{dataset}.csv"
    meta = pd.read_csv(data_dir / "FORECAST_META.csv").set_index("file_name")
    tv = int(args["tv_ratio"] * int(meta.loc[name, "length"]))
    ratios = args["train_ratio_in_tv"]
    train = int(tv * ratios.get(name, ratios["__default__"]))
    return read_data(str(data_dir / name)).iloc[:train].values.std(0)


STEP_SEGMENTS = [(1, 96), (97, 480), (481, 720)]


def step_errors(R: Results, ds: str = specs.PRED_DATASET, h: int = specs.PRED_HORIZON,
                beta: float = specs.PRED_BETA, seeds=specs.PRED_SEEDS, draw_example: bool = True) -> pd.DataFrame:
    """Test MSE at each forecast step, per seed and loss (saved-forecast runs), on the benchmark's scale.

    The archives are large (~1 GB per run for ETTm1 H720), so runs are loaded one at a time and only
    the per-step errors are kept; for the example seed, the one test window it plots is kept as well."""
    import gc
    sd = None
    rows, example, missing = [], None, False
    for seed in seeds:
        ref = None
        for loss in [specs.BASELINE] + specs.DECOMPOSED_LOSSES:     # baseline first: it picks the example window
            p = R.archive(Run(ds, h, loss, None if loss == specs.BASELINE else beta, seed=seed, need_predictions=True))
            if p is None:
                missing = True
                continue
            act, pred = load_predictions(p, h)
            if sd is None:
                sd = eval_scale(ds).astype(np.float32)               # same scale as mse_norm in the main tables
            if ref is None:
                ref = act[::97, ::31].copy()                         # cheap fingerprint of the test windows
            elif not np.allclose(act[::97, ::31], ref):
                raise ValueError(f"test windows differ between runs (seed {seed})")
            err = (pred - act) / sd
            e = (err ** 2).mean(axis=(0, 2))                         # MSE at each forecast step
            rows += [{"seed": seed, "horizon": h, "loss": loss, "step": i + 1, "mse": float(v)}
                     for i, v in enumerate(e)]
            if draw_example and seed == specs.PRED_SEED:
                example = example_window(example, loss, act / sd, pred / sd, err)
            del act, pred, err
            gc.collect()
    R.report_missing("saved forecasts")
    if example is not None:
        fig_forecast_example(example)
    return pd.DataFrame(rows)


def example_window(example, loss, act, pred, err):
    """Keep only what the forecast-example figure needs: one test window of the target channel.

    The window is chosen by rule on the baseline (median error), so the baseline must come first."""
    ch = act.shape[-1] - 1                                      # target channel (OT)
    L = specs.arch_params(specs.PRED_DATASET, specs.PRED_HORIZON)["seq_len"]   # the model's look-back window
    if example is None:
        base_err = (err[..., ch] ** 2).mean(1)
        valid = np.arange(L, len(base_err))
        k = int(valid[np.argsort(base_err[valid])[len(valid) // 2]])           # median-difficulty window
        example = {"k": k, "n": len(base_err), "look": act[k - L:k, 0, ch].copy(),  # stride-1 windows
                   "truth": act[k, :, ch].copy(), "preds": {}}
    example["preds"][loss] = pred[example["k"], :, ch].copy()
    return example


# Per-step errors also for the setting where the decomposed losses gain most (ETTh2, H = 720, beta
# chosen on validation); its forecasts were saved for one seed only.
EXTRA_STEP_SETTING = ("ETTh2", 720, 0.8, [specs.SEEDS[0]])


def fig_error_by_step_extra(R: Results):
    """Per-step figure and tables for EXTRA_STEP_SETTING, written with a _<dataset>_H<horizon> suffix."""
    ds, h, beta, seeds = EXTRA_STEP_SETTING
    steps = step_errors(R, ds, h, beta, seeds, draw_example=False)
    fig_error_by_step(steps, ds, h, f"{beta:g} (chosen on validation)", suffix=f"_{ds}_H{h}")


def step_segment_table(steps: pd.DataFrame) -> pd.DataFrame:
    """% change in test MSE vs the baseline over segments of the horizon, per seed and decomposed loss."""
    rows = []
    for (seed, h), g in steps.groupby(["seed", "horizon"]):
        p = g.pivot(index="step", columns="loss", values="mse")
        for lo, hi in STEP_SEGMENTS + [(1, h)]:
            q = p.loc[lo:hi]
            for dec in specs.DECOMPOSED_LOSSES:
                if dec in q and specs.BASELINE in q:
                    rows.append({"seed": seed, "horizon": h, "loss": dec, "steps": f"{lo}-{hi}",
                                 "pct_mse": pct(q[dec].mean(), q[specs.BASELINE].mean())})
    return pd.DataFrame(rows)


def fig_error_by_step(steps: pd.DataFrame, ds: str = specs.PRED_DATASET, h: int = specs.PRED_HORIZON,
                      beta_label: str = None, suffix: str = ""):
    """Left: test MSE at each forecast step (mean over seeds). Right: % change vs the baseline, per seed.
    suffix names the outputs of a setting other than the main saved-forecast one."""
    if steps.empty:
        print(f"  [error-by-step{suffix}] saved forecasts not available yet - skipped")
        return
    steps.to_csv(TAB_DIR / f"error_by_step{suffix}.csv", index=False)
    seg = step_segment_table(steps)
    seg.to_csv(TAB_DIR / f"error_by_step_segments{suffix}.csv", index=False)
    seeds = sorted(steps.seed.unique())
    one = len(seeds) == 1
    k = max(1, h // 48)                                          # light smoothing for readability
    smooth = lambda y: np.convolve(y, np.ones(k) / k, mode="valid")
    x = np.arange(h - k + 1) + 1 + (k - 1) / 2
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6.6) if FOR_SLIDES else (11, 3.8))
    mean = steps.groupby(["loss", "step"]).mse.mean().unstack("loss")
    for loss in [specs.BASELINE] + specs.DECOMPOSED_LOSSES:
        if loss in mean:
            ax1.plot(x, smooth(mean[loss].values), color=LOSS_COLOR[loss], lw=2, label=disp(loss))
    ax1.set_title(f"Test MSE at each step (seed {seeds[0]})" if one else f"Test MSE at each step (mean of {len(seeds)} seeds)")
    ax1.set_ylabel("test MSE at that step")
    for dec in specs.DECOMPOSED_LOSSES:
        per_seed = []
        for s_ in seeds:
            p = steps[steps.seed == s_].pivot(index="step", columns="loss", values="mse")
            if dec not in p or specs.BASELINE not in p:
                continue
            r = 100 * (smooth(p[dec].values) / smooth(p[specs.BASELINE].values) - 1)
            per_seed.append(r)
            if not one:
                ax2.plot(x, r, color=LOSS_COLOR[dec], lw=0.9, alpha=0.4)
        if per_seed:
            ax2.plot(x, np.mean(per_seed, 0), color=LOSS_COLOR[dec], lw=2.2, label=disp(dec))
    ax2.axhline(0, color=C_BASE, lw=1.2)
    for lo, _ in STEP_SEGMENTS[1:]:
        ax2.axvline(lo, color="#cccccc", lw=0.8, ls=":")
    ax2.set_title(f"Change vs {disp(specs.BASELINE)}" + ("" if one else " (thin: each seed)"))
    ax2.set_ylabel("% change (below 0 = better)")
    for ax in (ax1, ax2):
        ax.set_xlabel("forecast step")
    ax1.legend(fontsize="medium")
    ax2.legend(fontsize="medium")
    suptitle(fig, f"Where along the forecast does the error change? ({ds}, H = {h})", y=1.03)
    fig.tight_layout()
    savefig(fig, f"result_error_by_forecast_step{suffix}",
            f"Seed{'' if one else 's'} {', '.join(map(str, seeds))}; β = {beta_label or pred_beta_label()}. "
            "Errors on the benchmark's normalized scale, "
            f"averaged over all test windows and channels; moving average over {k} steps.")


def fig_forecast_example(ex):
    """Plot one test window (median baseline difficulty) with ground truth and the three forecasts."""
    h, L = specs.PRED_HORIZON, len(ex["look"])
    fig, ax = plt.subplots(figsize=(16, 6.6) if FOR_SLIDES else (10, 3.6))
    ax.plot(np.arange(-L, 0), ex["look"], color="#aaaaaa", lw=1.4, label="history")
    ax.plot(np.arange(h), ex["truth"], color="#191919", lw=1.8, ls="--", label="ground truth")
    for loss in [specs.BASELINE] + specs.DECOMPOSED_LOSSES:
        if loss not in ex["preds"]:
            continue
        e = ((ex["preds"][loss] - ex["truth"]) ** 2).mean()
        ax.plot(np.arange(h), ex["preds"][loss], color=LOSS_COLOR[loss], lw=2, label=f"{disp(loss)} (MSE {e:.3f})")
    ax.axvline(0, color="#cccccc", lw=1)
    ax.set_xlabel("time step (0 = forecast start)")
    ax.set_ylabel("OT (scaled)")
    ax.set_title(f"{specs.PRED_DATASET} H = {h}: one test window (median difficulty for {disp(specs.BASELINE)})")
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi + 0.3 * (hi - lo))                   # headroom so the legend does not cover the data
    ax.legend(fontsize="small", ncol=3, loc="upper left")
    savefig(fig, "result_forecast_example",
            f"Window {ex['k']} of {ex['n']}, chosen by rule (median baseline error), not by hand. "
            f"Seed {specs.PRED_SEED}, β = {pred_beta_label()}.")


# Two settings discussed in the report: where DBLoss is worse than ArctanLoss at the default beta
# (ETTm1, H = 96) and where it gains most (ETTh2, H = 720, beta chosen on validation). Seed 2021.
# pick: "median" = the window with the median baseline error on OT (a typical window);
#       "best"   = an illustration of where DBLoss works: the channel with its largest test-set gain
#                  over the baseline, and on it the window where it beats the baseline by the most;
#       "worst"  = the mirror image, an illustration of where DBLoss fails.
DECOMP_CASES = [("ETTm1", 96, specs.DEFAULT_BETA, "DBLoss worse", "worst"),
                ("ETTh2", 720, 0.8, "DBLoss gains most", "best")]
ETT_CHANNELS = ["HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL", "OT"]
DECOMP_SEED = specs.SEEDS[0]


def decompose(x: np.ndarray, alpha: float):
    """(season, trend) of [windows, steps, channels] arrays with the decomposition DBLoss uses (EMA trend)."""
    import torch
    from ts_benchmark.baselines.utils import DECOMP
    out_s, out_t = [], []
    with torch.no_grad():
        for i in range(0, len(x), 512):
            s_, t_ = DECOMP(alpha)(torch.from_numpy(np.ascontiguousarray(x[i:i + 512])))
            out_s.append(s_.numpy()), out_t.append(t_.numpy())
    return np.concatenate(out_s), np.concatenate(out_t)


def fig_decomposition_case(R: Results, ds: str, h: int, beta: float, tag: str, pick: str = "median",
                           seed: int = DECOMP_SEED):
    """One test window of one setting: the forecast, then its trend and seasonal part as DBLoss splits them,
    with each loss's prediction of each part. Titles: whole-test-set change vs the baseline."""
    import gc
    losses = [specs.BASELINE] + specs.DECOMPOSED_LOSSES
    paths = {l: R.archive(Run(ds, h, l, None if l == specs.BASELINE else beta, seed=seed, need_predictions=True))
             for l in losses}
    if any(v is None for v in paths.values()):
        print(f"  [decomposition] saved forecasts for {ds} H{h} missing - skipped")
        return None
    sd = eval_scale(ds).astype(np.float32)                       # benchmark scale, as in the main tables
    act, preds = None, {}
    for l in losses:
        a_, p_ = load_predictions(paths[l], h)
        act = a_ / sd if act is None else act
        preds[l] = p_ / sd
        del a_, p_
    act_s, act_t = decompose(act, specs.ALPHA)
    comp, rows = {}, []
    for l in losses:
        s_, t_ = decompose(preds[l], specs.ALPHA)
        comp[l] = {"season": s_, "trend": t_}
        rows.append({"dataset": ds, "horizon": h, "beta": beta, "seed": seed, "loss": l,
                     "mse": float(((preds[l] - act) ** 2).mean()),
                     "trend_mae": float(np.abs(t_ - act_t).mean()),
                     "season_mse": float(((s_ - act_s) ** 2).mean())})
    tab = pd.DataFrame(rows).set_index("loss")
    per_channel = {l: {"mse": ((preds[l] - act) ** 2).mean(axis=(0, 1)),
                       "trend_mae": np.abs(comp[l]["trend"] - act_t).mean(axis=(0, 1)),
                       "season_mse": ((comp[l]["season"] - act_s) ** 2).mean(axis=(0, 1))} for l in losses}
    L = specs.arch_params(ds, h)["seq_len"]
    n_hist = min(L, max(48, h // 4))                             # a short stretch of history keeps the forecast readable
    names = ETT_CHANNELS if ds.startswith("ETT") else [str(i) for i in range(act.shape[-1])]
    if pick in ("best", "worst"):
        sign = 1 if pick == "best" else -1                                      # +1: DBLoss gain, -1: DBLoss loss
        per_ch = {l: ((preds[l] - act) ** 2).mean(axis=(0, 1)) for l in (specs.BASELINE, "DBLoss")}
        ch = int(np.argmax(-sign * per_ch["DBLoss"] / per_ch[specs.BASELINE]))  # largest relative test-set change
        gain = ((preds[specs.BASELINE][..., ch] - act[..., ch]) ** 2).mean(1) \
            - ((preds["DBLoss"][..., ch] - act[..., ch]) ** 2).mean(1)
        valid = np.arange(n_hist, len(gain))
        k = int(valid[np.argmax(sign * gain[valid])])                           # largest gain / loss on that channel
        what = ("works", "gain", "beats", "by the most") if pick == "best" else ("fails", "loss", "loses to", "by the most")
        how = (f"Chosen to illustrate where DBLoss {what[0]}: channel {names[ch]} (largest test-set {what[1]}, "
               f"{pct(per_ch['DBLoss'][ch], per_ch[specs.BASELINE][ch]):+.1f}%) and the window where DBLoss {what[2]} "
               f"{disp(specs.BASELINE)} {what[3]};\nnot a typical window")
    else:
        ch = act.shape[-1] - 1                                                  # target channel (OT)
        base_err = ((preds[specs.BASELINE][..., ch] - act[..., ch]) ** 2).mean(1)
        valid = np.arange(n_hist, len(base_err))
        k = int(valid[np.argsort(base_err[valid])[len(valid) // 2]])           # median-difficulty window
        how = f"Window chosen by rule: median {disp(specs.BASELINE)} error on {names[ch]}"
    def change(m):
        """DBLoss change vs the baseline: all channels, and the plotted channel."""
        allc = pct(tab.loc["DBLoss", m], tab.loc[specs.BASELINE, m])
        one = pct(per_channel["DBLoss"][m][ch], per_channel[specs.BASELINE][m][ch])
        return f"DBLoss {allc:+.1f}% (all channels), {one:+.1f}% ({names[ch]})"
    x = np.arange(h)
    fig, axes = plt.subplots(3, 1, figsize=(16, 14) if FOR_SLIDES else (10, 8.4),
                             gridspec_kw={"height_ratios": [1.3, 1, 1]})
    ax = axes[0]
    ax.plot(np.arange(-n_hist, 0), act[k - n_hist:k, 0, ch], color="#aaaaaa", lw=1.4, label="history")
    ax.plot(x, act[k, :, ch], color="#191919", lw=1.8, ls="--", label="ground truth")
    for l in losses:
        e = ((preds[l][k, :, ch] - act[k, :, ch]) ** 2).mean()
        ax.plot(x, preds[l][k, :, ch], color=LOSS_COLOR[l], lw=2, label=f"{disp(l)} (MSE in this window {e:.3f})")
    ax.axvline(0, color="#cccccc", lw=1)
    ax.set_title(f"Forecast. Test MSE vs {disp(specs.BASELINE)}: {change('mse')}", fontsize="medium")
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi + 0.35 * (hi - lo))                      # headroom for the legend
    ax.legend(fontsize="small", ncol=3, loc="upper left")
    for ax, part, truth, metric, name in [(axes[1], "trend", act_t, "trend_mae", "Trend (EMA, α = %g). Trend MAE" % specs.ALPHA),
                                          (axes[2], "season", act_s, "season_mse", "Seasonal part. Seasonal MSE")]:
        ax.plot(x, truth[k, :, ch], color="#191919", lw=1.8, ls="--", label="ground truth")
        for l in losses:
            ax.plot(x, comp[l][part][k, :, ch], color=LOSS_COLOR[l], lw=2, label=disp(l))
        ax.set_title(f"{name} vs {disp(specs.BASELINE)}: {change(metric)}", fontsize="medium")
        ax.set_xlim(axes[0].get_xlim())
    for ax in axes:
        ax.set_ylabel(f"{names[ch]} (scaled)")
    axes[2].set_xlabel("time step (0 = forecast start)")
    suptitle(fig, f"{ds} H = {h} ({tag}, β = {beta:g}): one test window and its decomposition", y=1.01)
    fig.tight_layout()
    savefig(fig, f"result_decomposition_{ds}_H{h}",
            f"{how}. Window {k} of {len(act)}, seed {seed}.\n"
            "Trend and seasonal part computed on the forecast window, as in DBLoss.\n"
            "Percentages: whole test set; each part with the error its DBLoss term uses (trend: MAE, seasonal: MSE).")
    del act, preds, comp, act_s, act_t
    gc.collect()
    return tab.reset_index()


def fig_decomposition_cases(R: Results):
    """Decomposition figure for each of DECOMP_CASES, and the whole-test-set errors behind them."""
    tabs = [fig_decomposition_case(R, ds, h, beta, tag, pick) for ds, h, beta, tag, pick in DECOMP_CASES]
    tabs = [t for t in tabs if t is not None]
    if tabs:
        pd.concat(tabs).to_csv(TAB_DIR / "decomposition_cases.csv", index=False)


# ---------------------------------------------------------------------------
# Level vs shape: what the decomposed losses change in the forecast
# ---------------------------------------------------------------------------
# Every setting with saved forecasts for the baseline and both decomposed losses. Each window's MSE splits
# exactly into a level part (squared mean error over the horizon) and a shape part (error variance around it).
LEVEL_SETTINGS = [("ETTh2", 720, 0.8, [specs.SEEDS[0]]),
                  ("ETTm1", 96, specs.DEFAULT_BETA, [specs.SEEDS[0]]),
                  ("ETTm1", 720, specs.DEFAULT_BETA, list(specs.PRED_SEEDS))]
N_DECILES = 10


def level_shape_one(R: Results, ds: str, h: int, beta: float, seed: int):
    """Level/shape split and level tracking for one setting and seed, over all test windows and channels.

    The test windows are stride-1, so the last history value of window k is the first true value of
    window k-1; window 0 has no such value and is left out."""
    import gc
    losses = [specs.BASELINE] + specs.DECOMPOSED_LOSSES
    paths = {l: R.archive(Run(ds, h, l, None if l == specs.BASELINE else beta, seed=seed, need_predictions=True))
             for l in losses}
    if any(v is None for v in paths.values()):
        print(f"  [level/shape] saved forecasts for {ds} H{h} seed {seed} missing - skipped")
        return [], []
    sd = eval_scale(ds).astype(np.float32)
    act, preds = None, {}
    for l in losses:
        a_, p_ = load_predictions(paths[l], h)
        act = a_ / sd if act is None else act
        preds[l] = p_ / sd
        del a_, p_
    if not np.allclose(act[1:, 0], act[:-1, 1]):
        raise ValueError(f"{ds} H{h}: test windows are not stride-1, the last history value is unknown")
    last = act[:-1, 0, :]                                        # last history value of windows 1..
    y = act[1:]
    true_change = y.mean(1) - last                               # [windows, channels]
    decile = pd.qcut(true_change.ravel(), N_DECILES, labels=False)
    summary, by_decile, mse_win = [], [], {}
    for l in losses:
        err = preds[l][1:] - y
        level = err.mean(1) ** 2                                 # level part of each window's MSE
        shape = err.var(1)                                       # shape part; level + shape = MSE
        mse_win[l] = level + shape
        change = (preds[l][1:].mean(1) - last).ravel()           # predicted level change
        summary.append({"dataset": ds, "horizon": h, "beta": beta, "seed": seed, "loss": l,
                        "mse": float(mse_win[l].mean()), "level_part": float(level.mean()),
                        "shape_part": float(shape.mean()),
                        "level_slope": float(np.polyfit(true_change.ravel(), change, 1)[0]),
                        "level_corr": float(np.corrcoef(true_change.ravel(), change)[0, 1]),
                        "mean_abs_pred_change": float(np.abs(change).mean()),
                        "mean_abs_true_change": float(np.abs(true_change).mean()),
                        "mean_pred_level_minus_baseline":
                            float((preds[l][1:].mean(1) - preds[specs.BASELINE][1:].mean(1)).mean())})
        del err, level, shape
    for l in specs.DECOMPOSED_LOSSES:
        d_mse = (mse_win[l] - mse_win[specs.BASELINE]).ravel()
        d_lvl = (preds[l][1:].mean(1) - preds[specs.BASELINE][1:].mean(1)).ravel()
        t = pd.DataFrame({"decile": decile, "true_change": true_change.ravel(), "d_level": d_lvl, "d_mse": d_mse})
        g = t.groupby("decile").agg(true_change=("true_change", "mean"), level_minus_baseline=("d_level", "mean"),
                                    d_mse=("d_mse", "mean"), win_rate=("d_mse", lambda v: float((v < 0).mean())))
        g = g.reset_index().assign(dataset=ds, horizon=h, beta=beta, seed=seed, loss=l)
        by_decile.append(g)
    del act, preds, mse_win
    gc.collect()
    return summary, by_decile


def level_shape_tables(R: Results):
    """Run level_shape_one over LEVEL_SETTINGS; write results/tables/level_shape*.csv."""
    summary, deciles = [], []
    for ds, h, beta, seeds in LEVEL_SETTINGS:
        for seed in seeds:
            s_, d_ = level_shape_one(R, ds, h, beta, seed)
            summary += s_
            deciles += d_
    if not summary:
        return None, None
    summ = pd.DataFrame(summary)
    base = summ[summ.loss == specs.BASELINE].set_index(["dataset", "horizon", "seed"])
    for m in ("mse", "level_part", "shape_part"):
        summ[f"{m}_pct"] = [pct(r[m], base.loc[(r.dataset, r.horizon, r.seed), m]) for _, r in summ.iterrows()]
    d_total = [r.mse - base.loc[(r.dataset, r.horizon, r.seed), "mse"] for _, r in summ.iterrows()]
    d_level = [r.level_part - base.loc[(r.dataset, r.horizon, r.seed), "level_part"] for _, r in summ.iterrows()]
    summ["level_share_of_change"] = [dl / dt if dt else np.nan for dl, dt in zip(d_level, d_total)]
    dec = pd.concat(deciles, ignore_index=True)
    summ.to_csv(TAB_DIR / "level_shape.csv", index=False)
    dec.to_csv(TAB_DIR / "level_shape_deciles.csv", index=False)
    return summ, dec


def fig_level_shape(summ: pd.DataFrame, dec: pd.DataFrame):
    """Top: % change vs the baseline in MSE and its level and shape parts. Bottom: share of windows the
    decomposed loss wins, by decile of the true level change. One column per setting; mean over seeds."""
    if summ is None:
        print("  [level/shape] no saved forecasts - skipped")
        return
    settings = [(ds, h, beta) for ds, h, beta, _ in LEVEL_SETTINGS
                if ((summ.dataset == ds) & (summ.horizon == h)).any()]
    fig, axes = plt.subplots(2, len(settings), figsize=(18, 10) if FOR_SLIDES else (4.2 * len(settings), 6.4),
                             squeeze=False)
    parts = [("mse_pct", "MSE"), ("level_part_pct", "level part"), ("shape_part_pct", "shape part")]
    for j, (ds, h, beta) in enumerate(settings):
        s_ = summ[(summ.dataset == ds) & (summ.horizon == h)]
        n_seeds = s_.seed.nunique()
        ax = axes[0, j]
        w = 0.36
        for i, l in enumerate(specs.DECOMPOSED_LOSSES):
            g = s_[s_.loss == l]
            means = [g[c].mean() for c, _ in parts]
            xs = np.arange(len(parts)) + (i - 0.5) * w
            ax.bar(xs, means, width=w * 0.92, color=LOSS_COLOR[l], label=disp(l))
            if n_seeds > 1:
                for c_i, (c, _) in enumerate(parts):
                    ax.plot([xs[c_i]] * n_seeds, g[c], "o", ms=3, color="#191919", zorder=3)
        ax.axhline(0, color=C_BASE, lw=1)
        ax.set_xticks(range(len(parts)), [n for _, n in parts])
        ax.set_title(f"{setting_label(ds, h)}, β = {beta:g} ({'seed ' + str(s_.seed.iloc[0]) if n_seeds == 1 else f'{n_seeds} seeds'})",
                     fontsize="medium")
        ax.grid(axis="x", visible=False)
        if j == 0:
            ax.set_ylabel(f"% change vs {disp(specs.BASELINE)}")
        ax = axes[1, j]
        d_ = dec[(dec.dataset == ds) & (dec.horizon == h)]
        for l in specs.DECOMPOSED_LOSSES:
            g = d_[d_.loss == l].groupby("decile")[["true_change", "win_rate"]].mean()
            ax.plot(g.index + 1, 100 * g.win_rate, "o-", color=LOSS_COLOR[l], lw=2, ms=5, label=disp(l))
        ax.axhline(50, color=C_BASE, lw=1)
        ax.set_xticks(range(1, N_DECILES + 1))
        ax.set_xlabel("decile of true level change\n(1 = falls most, 10 = rises most)")
        if j == 0:
            ax.set_ylabel("% of windows better\nthan the baseline")
    axes[0, 0].legend(fontsize="small")
    suptitle(fig, "What the decomposed losses change: forecast level or shape?", y=1.03)
    fig.tight_layout()
    savefig(fig, "result_level_shape",
            "All test windows and channels. Level part: squared mean error over the horizon; shape part: error variance "
            "around that mean (level + shape = MSE).\nTrue level change: mean of the true horizon minus the last "
            "history value. Dots: individual seeds.")


README_START, README_END = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"
REPRO_START, REPRO_END = "<!-- REPRO:START -->", "<!-- REPRO:END -->"
PAPER_RESULTS = PROJECT_ROOT / "results" / "reference" / "xpatch_paper_results.csv"


def replace_block(start: str, end: str, block: str):
    """Replace the text between two marker comments in README.md (no-op if absent)."""
    readme = PROJECT_ROOT / "README.md"
    text = readme.read_text()
    if start not in text or end not in text:
        return False
    a, b = text.index(start), text.index(end) + len(end)
    readme.write_text(text[:a] + start + "\n" + block + "\n" + end + text[b:])
    return True


def reproduction_table(df: pd.DataFrame) -> pd.DataFrame:
    """Our ArctanLoss baseline (mean and sd over seeds) next to the xPatch paper's reported results."""
    paper = pd.read_csv(PAPER_RESULTS, comment="#")
    base = df.drop_duplicates(["dataset", "horizon", "seed"])
    rows = []
    for ds, h in SETTINGS:
        b = base[(base.dataset == ds) & (base.horizon == h)]
        p = paper[(paper.dataset == ds) & (paper.horizon == h)]
        if b.base_mse.notna().sum() == 0 or p.empty:
            continue
        row = {"dataset": ds, "horizon": h, "n_seeds": int(b.base_mse.notna().sum())}
        for m in ("mse", "mae"):
            row[f"paper_{m}"] = float(p[m].iloc[0])
            row[f"ours_{m}_mean"] = b[f"base_{m}"].mean()
            row[f"ours_{m}_sd"] = b[f"base_{m}"].std(ddof=1)
            row[f"diff_{m}_pct"] = pct(row[f"ours_{m}_mean"], row[f"paper_{m}"])
        rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(TAB_DIR / "reproduction_vs_xpatch_paper.csv", index=False)
    lines = ["| Dataset | Horizon | Paper MSE | Ours MSE | Δ | Paper MAE | Ours MAE | Δ |", "|" + "---|" * 8]
    for r in out.itertuples():
        lines.append(f"| {r.dataset} | {r.horizon} | {r.paper_mse:.3f} | {r.ours_mse_mean:.3f} ± {r.ours_mse_sd:.3f} | "
                     f"{r.diff_mse_pct:+.1f}% | {r.paper_mae:.3f} | {r.ours_mae_mean:.3f} ± {r.ours_mae_sd:.3f} | "
                     f"{r.diff_mae_pct:+.1f}% |")
    block = "\n".join([
        f"xPatch trained with its own loss (ArctanLoss) in this repository, mean ± sd over seeds "
        f"{', '.join(map(str, specs.SEEDS))}, next to the results reported in the xPatch paper.", "",
        *lines, "", "*Generated by `scripts/assess_losses.py` from `results/reference/xpatch_paper_results.csv`.*"])
    if replace_block(REPRO_START, REPRO_END, block):
        print("  updated the reproduction table in README.md")
    return out


def write_readme_table(df: pd.DataFrame, summ: pd.DataFrame):
    """Replace the block between the RESULTS markers in README.md with the beta = 0.5 results table."""
    readme = PROJECT_ROOT / "README.md"
    text = readme.read_text()
    if README_START not in text or README_END not in text:
        return
    mark = {"better": " ✓", "worse": " ✗"}
    head = ["Dataset", "Horizon", f"{disp(specs.BASELINE)} MSE / MAE"]
    for dec in specs.DECOMPOSED_LOSSES:
        head += [f"{disp(dec)} ΔMSE", f"{disp(dec)} ΔMAE"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for ds, h in SETTINGS:
        g = df[(df.dataset == ds) & (df.horizon == h)]
        b = g.drop_duplicates("seed")
        row = [ds, str(h), f"{b.base_mse.mean():.3f} / {b.base_mae.mean():.3f}"]
        for dec in specs.DECOMPOSED_LOSSES:
            gg = g[g.decomposed == dec]
            v = summ[(summ.dataset == ds) & (summ.horizon == h) & (summ.comparison == f"{disp(dec)} vs {disp(specs.BASELINE)}")]
            verdict = mark.get(v.fixed_verdict.iloc[0], "") if len(v) else ""
            row += [f"{gg.fixed_pct_mse.mean():+.1f}%{verdict}", f"{gg.fixed_pct_mae.mean():+.1f}%"]
        lines.append("| " + " | ".join(row) + " |")
    block = "\n".join([
        README_START,
        f"Test error with β = {specs.DEFAULT_BETA} (no tuning), mean over seeds {', '.join(map(str, specs.SEEDS))}. "
        f"Δ is the change relative to {disp(specs.BASELINE)}; negative is better. "
        f"✓ / ✗: better / worse, two-sided paired t-test on the per-seed changes, p < {ALPHA_TEST}; "
        "unmarked: no clear difference. MSE and MAE are on standardized data.",
        "",
        *lines,
        "",
        "*Generated by `scripts/assess_losses.py`.*",
        README_END])
    a, b = text.index(README_START), text.index(README_END) + len(README_END)
    readme.write_text(text[:a] + block + text[b:])
    print("  updated the results table in README.md")


def slide_figures(out_dir: Path):
    """Re-render the figures for presentation slides: larger text, no figure titles or footnotes."""
    global FIG_DIR, FOR_SLIDES
    FIG_DIR, FOR_SLIDES = out_dir, True
    plt.rcParams.update({"font.size": 20, "axes.titlesize": 22, "axes.labelsize": 20,
                         "xtick.labelsize": 18, "ytick.labelsize": 18, "legend.fontsize": 18,
                         "lines.markersize": 9})
    R = Results()
    df = collect(R)
    fig_headline(df)
    fig_sweep(sweep_table(R, "beta"), "beta", "backup_beta_sensitivity", "", "β (seasonal weight)")
    fig_beta_cost(selection_table(R), df, summarize(df))
    fig_decomposition_cases(R)
    fig_level_shape(*level_shape_tables(R))
    fig_error_by_step(step_errors(R))          # last: loads the large saved-forecast archives
    fig_error_by_step_extra(R)
    print(f"wrote slide figures to {out_dir}")


def main():
    """Build all tables and figures (or, with --slides DIR, only slide-size figures)."""
    if len(sys.argv) == 3 and sys.argv[1] == "--slides":
        return slide_figures(Path(sys.argv[2]))
    R = Results()
    df = collect(R)
    summ = summarize(df)
    summ = pd.concat([summ, reference_rows(R)], ignore_index=True) \
        .sort_values(["dataset", "horizon"], kind="stable").reset_index(drop=True)
    beta = sweep_table(R, "beta")
    mech = mechanism_table(R)
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(TAB_DIR / "assessment_per_seed.csv", index=False)
    summ.to_csv(TAB_DIR / "assessment_summary.csv", index=False)
    beta.to_csv(TAB_DIR / "assessment_beta.csv", index=False)
    mech.to_csv(TAB_DIR / "assessment_mechanism.csv", index=False)
    sel = selection_table(R)
    sel.to_csv(TAB_DIR / "beta_selection.csv", index=False)
    cols = write_markdown(summ)
    write_readme_table(df, summ)
    reproduction_table(df)
    check_pred_beta(df)

    fig_headline(df)
    fig_sweep(beta, "beta", "backup_beta_sensitivity",
              f"Effect of β: % change in test MSE vs {disp(specs.BASELINE)}", "β (seasonal weight)")
    fig_beta_cost(sel, df, summ)
    fig_decomposition_cases(R)
    fig_level_shape(*level_shape_tables(R))
    # last: loads the large saved-forecast archives (several GB), so a failure here cannot block the rest
    fig_error_by_step(step_errors(R))
    fig_error_by_step_extra(R)

    pd.set_option("display.width", 250)
    print(summ[cols].to_string(index=False))
    print("\nwrote results/assessment_summary.md, results/tables/assessment_*.csv, figures/result_*, figures/backup_*")


if __name__ == "__main__":
    main()

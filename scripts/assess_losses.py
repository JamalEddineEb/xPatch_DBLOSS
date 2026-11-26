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
  figures/result_error_by_forecast_step.*  test MSE at each forecast step (saved-forecast runs)
  figures/result_forecast_example.*        one real test window, chosen by rule
  figures/backup_beta_sensitivity.*        sensitivity to beta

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
from results_lib import PROJECT_ROOT, Results, pct  # noqa: E402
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


def verdict(d: pd.Series, noise: float) -> str:
    """Conservative call from per-seed % changes (negative = decomposed loss better)."""
    d = d.dropna()
    if len(d) < len(specs.SEEDS):
        return f"incomplete ({len(d)}/{len(specs.SEEDS)} seeds)"
    if (d < 0).all() and abs(d.mean()) > 2 * noise:
        return "better"
    if (d > 0).all() and abs(d.mean()) > 2 * noise:
        return "worse"
    return "no clear difference"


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
            row[f"{k}_seeds_better"] = f"{int((d < 0).sum())}/{int(d.notna().sum())}"
            row[f"{k}_pct_mae_mean"] = g[f"{k}_pct_mae"].mean()
            row[f"{k}_verdict"] = verdict(d, noise if np.isfinite(noise) else 0.0)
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
                            f"{k}_verdict": verdict(d, noise if np.isfinite(noise) else 0.0)})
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


def write_markdown(summ: pd.DataFrame):
    """Write results/assessment_summary.md from the summary table; returns the columns used."""
    cols = ["dataset", "horizon", "comparison", "seed_noise_pct", "selected_pct_mse_mean", "selected_pct_mse_sd",
            "selected_seeds_better", "selected_verdict", "selected_pct_mae_mean", "fixed_pct_mse_mean",
            "fixed_seeds_better", "fixed_verdict", "fixed_pct_mae_mean", "selected_betas", "val_picked_test_best"]
    md = summ[cols].copy()
    for c in md.columns:
        if md[c].dtype.kind == "f":
            md[c] = md[c].map(lambda v: "" if pd.isna(v) else (f"{v:+.2f}" if "mean" in c else f"{v:.2f}"))
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(v) for v in r) + " |" for r in md.itertuples(index=False)]
    (PROJECT_ROOT / "results" / "assessment_summary.md").write_text(
        f"% change in test MSE vs the baseline loss (negative = decomposed loss better), {len(specs.SEEDS)} seeds. "
        "`seed_noise_pct` = relative std of the baseline across seeds. A verdict is 'better'/'worse' only if "
        "all seeds agree and the mean exceeds 2x seed noise.\n\n" + "\n".join(lines) + "\n")
    return cols


# ---------------------------------------------------------------------------
# Presentation figures
# ---------------------------------------------------------------------------

LOSS_COLOR = {"DBLoss": "#f47230", "ArctanDBLoss": "#257de0", "ArctanLoss": "#666666"}


def fig_headline(df: pd.DataFrame):
    """% change in test MSE and MAE vs ArctanLoss, beta = 0.5, mean and min-max over seeds."""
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
                ax.plot([v.min(), v.max()], [i + off, i + off], color=LOSS_COLOR[dec], lw=2, alpha=0.55)
                ax.plot(v.mean(), i + off, "o", color=LOSS_COLOR[dec], ms=8, mec="white",
                        label=disp(dec) if i == 0 else None)
                ax.annotate(f"{v.mean():+.1f}%", (v.max(), i + off), xytext=(5, 0), textcoords="offset points",
                            ha="left", va="center", fontsize="small", color="#191919")
                lim = max(lim, v.abs().max())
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
            f"Dot: mean of {len(specs.SEEDS)} seeds; line: range across seeds. α = {specs.ALPHA}.")


def load_predictions(path: Path, horizon: int):
    """Return (actual, predicted) arrays [windows, horizon, channels] from an archive saved with predictions."""
    import base64
    import pickle
    import tarfile
    with tarfile.open(path, "r:gz") as tar:
        m = tar.next()
        while not m.name.endswith(".csv"):
            m = tar.next()
        df = pd.read_csv(tar.extractfile(m), usecols=["actual_data", "inference_data"])

    def dec(cell):
        """Decode one base64-pickled array from the archive."""
        a = np.asarray(pickle.loads(base64.b64decode(cell)), dtype=np.float32)
        a = a[0] if a.ndim == 4 and a.shape[0] == 1 else a
        if a.ndim != 3 or a.shape[1] != horizon:
            raise ValueError(f"unexpected prediction shape {a.shape} in {path}")
        return a
    return dec(df.actual_data.iloc[0]), dec(df.inference_data.iloc[0])


def check_pred_beta(df: pd.DataFrame):
    """Warn if specs.PRED_BETA is not the validation-selected beta of the saved-forecast setting and seed."""
    g = df[(df.dataset == specs.PRED_DATASET) & (df.horizon == specs.PRED_HORIZON) & (df.seed == specs.PRED_SEED)]
    for r in g.itertuples():
        if pd.notna(r.selected_beta) and not np.isclose(r.selected_beta, specs.PRED_BETA):
            print(f"  WARNING: {r.decomposed} selected beta {r.selected_beta:g} != specs.PRED_BETA {specs.PRED_BETA:g}")


def prediction_sets(R: Results):
    """{horizon: (actual, {loss: pred})} for the saved-forecast runs, channels standardized."""
    out = {}
    for h in [specs.PRED_HORIZON]:
        preds, act = {}, None
        for loss in [specs.BASELINE] + specs.DECOMPOSED_LOSSES:
            beta = None if loss == specs.BASELINE else specs.PRED_BETA
            p = R.archive(Run(specs.PRED_DATASET, h, loss, beta, seed=specs.PRED_SEED, need_predictions=True))
            if p is None:
                continue
            a, pr = load_predictions(p, h)
            if act is None:
                act = a
            elif a.shape != act.shape or not np.allclose(a, act):
                raise ValueError(f"test windows differ between runs at H{h}")
            preds[loss] = pr
        if act is not None and len(preds) == 1 + len(specs.DECOMPOSED_LOSSES):
            flat = act.reshape(-1, act.shape[-1])
            mu, sd = flat.mean(0), flat.std(0) + 1e-8
            out[h] = ((act - mu) / sd, {k: (v - mu) / sd for k, v in preds.items()})
    R.report_missing("saved forecasts")
    return out


def fig_error_by_step(sets):
    """Test MSE at each forecast step for the three losses (saved-forecast runs)."""
    if not sets:
        print("  [error-by-step] saved forecasts not available yet - skipped")
        return
    fig, axes = plt.subplots(1, len(sets), figsize=(16, 6.6) if FOR_SLIDES else (8, 3.8))
    axes = np.atleast_1d(axes)
    rows = []
    for ax, (h, (act, preds)) in zip(axes, sets.items()):
        for loss, pr in preds.items():
            e = ((pr - act) ** 2).mean(axis=(0, 2))               # MSE at each forecast step
            k = max(1, h // 48)                                  # light smoothing for readability
            es = np.convolve(e, np.ones(k) / k, mode="valid")
            ax.plot(np.arange(len(es)) + 1 + (k - 1) / 2, es, color=LOSS_COLOR[loss], lw=2, label=disp(loss))
            rows += [{"horizon": h, "loss": loss, "step": i + 1, "mse": float(v)} for i, v in enumerate(e)]
        ax.set_title(f"{specs.PRED_DATASET}, H = {h}")
        ax.set_xlabel("forecast step")
        ax.set_ylabel("test MSE at that step")
    axes[0].legend(fontsize="medium")
    suptitle(fig, "Where along the forecast does the error change?", y=1.03)
    fig.tight_layout()
    pd.DataFrame(rows).to_csv(TAB_DIR / "error_by_step.csv", index=False)
    savefig(fig, "result_error_by_forecast_step",
            f"One seed ({specs.PRED_SEED}); β = {specs.PRED_BETA} (selected on validation). Errors on standardized data, "
            "averaged over all test windows and channels.")


def fig_forecast_example(sets):
    """Plot one test window (median baseline difficulty) with ground truth and the three forecasts."""
    h = specs.PRED_HORIZON
    if h not in sets:
        print("  [forecast example] saved forecasts not available yet - skipped")
        return
    act, preds = sets[h]
    ch = act.shape[-1] - 1                                   # target channel (OT)
    L = specs.arch_params(specs.PRED_DATASET, h)["seq_len"]   # the model's own look-back window
    base_err = ((preds[specs.BASELINE][..., ch] - act[..., ch]) ** 2).mean(1)
    valid = np.arange(L, len(base_err))
    k = int(valid[np.argsort(base_err[valid])[len(valid) // 2]])   # median-difficulty window
    look = act[k - L:k, 0, ch]                               # stride-1 windows: first step of earlier windows
    fig, ax = plt.subplots(figsize=(16, 6.6) if FOR_SLIDES else (10, 3.6))
    ax.plot(np.arange(-L, 0), look, color="#aaaaaa", lw=1.4, label="history")
    ax.plot(np.arange(h), act[k, :, ch], color="#191919", lw=1.8, ls="--", label="ground truth")
    for loss in [specs.BASELINE] + specs.DECOMPOSED_LOSSES:
        e = ((preds[loss][k, :, ch] - act[k, :, ch]) ** 2).mean()
        ax.plot(np.arange(h), preds[loss][k, :, ch], color=LOSS_COLOR[loss], lw=2,
                label=f"{disp(loss)} (MSE {e:.3f})")
    ax.axvline(0, color="#cccccc", lw=1)
    ax.set_xlabel("time step (0 = forecast start)")
    ax.set_ylabel("OT (standardized)")
    ax.set_title(f"{specs.PRED_DATASET} H = {h}: one test window (median difficulty for {disp(specs.BASELINE)})")
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi + 0.3 * (hi - lo))                   # headroom so the legend does not cover the data
    ax.legend(fontsize="small", ncol=3, loc="upper left")
    savefig(fig, "result_forecast_example",
            f"Window {k} of {len(base_err)}, chosen by rule (median baseline error), not by hand. "
            f"Seed {specs.PRED_SEED}, β = {specs.PRED_BETA} (selected on validation).")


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
        "✓ / ✗: better / worse on every seed by more than twice the baseline's seed-to-seed variation; "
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
    sets = prediction_sets(R)
    fig_error_by_step(sets)
    fig_forecast_example(sets)
    fig_sweep(sweep_table(R, "beta"), "beta", "backup_beta_sensitivity", "", "β (seasonal weight)")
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
    cols = write_markdown(summ)
    write_readme_table(df, summ)
    reproduction_table(df)
    check_pred_beta(df)

    fig_headline(df)
    sets = prediction_sets(R)
    fig_error_by_step(sets)
    fig_forecast_example(sets)
    fig_sweep(beta, "beta", "backup_beta_sensitivity",
              f"Effect of β: % change in test MSE vs {disp(specs.BASELINE)}", "β (seasonal weight)")

    pd.set_option("display.width", 250)
    print(summ[cols].to_string(index=False))
    print("\nwrote results/assessment_summary.md, results/tables/assessment_*.csv, figures/result_*, figures/backup_*")


if __name__ == "__main__":
    main()

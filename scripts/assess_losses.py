#!/usr/bin/env python3
"""Main comparison of the losses, from results/index.csv (design: experiments/specs.py).

    python scripts/index_results.py && python scripts/assess_losses.py

Needs only the run index (test metrics and validation MSE of every run), not the saved forecasts.
Nothing is typed in: every number comes from the index.

Outputs (labels of report/report.tex in brackets)
  results/tables/assessment_per_seed.csv           every paired comparison, one row per seed  [tab:main]
  results/tables/assessment_summary.csv            one row per setting and comparison         [tab:main, sec:main]
  results/assessment_summary.md                    the same, as a markdown table
  results/tables/assessment_beta.csv               % change in test MSE per beta              [fig:beta]
  results/tables/beta_selection.csv                validation and test MSE on the beta grid   [sec:beta, sec:discussion]
  results/tables/reproduction_vs_xpatch_paper.csv  ArctanLoss baseline vs the xPatch paper    [tab:repro]
  results/tables/control_absdbloss.csv             AbsDBLoss control                          [tab:control]
  results/tables/checkpoint_epochs.csv             epoch of lowest validation MSE             [sec:discussion, "Training length"]
  figures/result_change_vs_xpatch_loss.*           [fig:main]
  figures/result_beta_sensitivity.*                [fig:beta]
  figures/result_control_absdbloss.*               [fig:control]
  README.md                                        the two tables between the RESULTS / REPRO markers

Beta selection uses validation MSE at the checkpoint epoch only. Test results are never used to choose
anything. Holm's correction and the other statistics quoted in the text are computed from these tables
by scripts/report_stats.py.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from results_lib import (ALPHA_TEST, PROJECT_ROOT, TAB_DIR, Results, paired_test, pct,  # noqa: E402
                         plot_style, save_figure)
from experiments import specs  # noqa: E402
from experiments.specs import Run  # noqa: E402

C_BASE = "#666666"
SERIES = ["#257de0", "#f47230"]
LOSS_COLOR = {"DBLoss": "#f47230", "ArctanDBLoss": "#257de0", "ArctanLoss": "#666666"}
CONTROL_COLOR = {specs.CONTROL_REFERENCE: "#257de0", specs.CONTROL_DECOMP: "#f47230"}
SETTINGS = [(ds, h) for ds in specs.DATASETS for h in specs.HORIZONS]


def disp(loss):
    """Display name of a loss for figures and tables."""
    return specs.DISPLAY.get(loss, loss)


def setting_label(ds, h):
    """Row label for a dataset/horizon setting, e.g. 'ETTh1 H96'."""
    return f"{ds} H{h}"


def find(R, *a, **k):
    """Shortcut: R.find(Run(*args, **kwargs))."""
    return R.find(Run(*a, **k))


# ---------------------------------------------------------------------------
# Tables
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


def paired_pct(R, ds, h, base, dec_kwargs):
    """Per-seed % change in test MSE of the run described by `dec_kwargs` vs the baseline loss."""
    d = []
    for s in specs.SEEDS:
        b = R.mse(Run(ds, h, base, seed=s))
        v = R.mse(Run(ds, h, seed=s, **dec_kwargs))
        d.append(pct(v, b))
    R.missing = []
    return np.array(d, dtype=float)


def sweep_table(R: Results) -> pd.DataFrame:
    """Mean/sd over seeds of the % change in test MSE vs the baseline, for each beta."""
    rows = []
    for ds, h in SETTINGS:
        for base, dec in specs.PAIRS:
            for v in specs.BETAS:
                d = paired_pct(R, ds, h, base, dict(loss=dec, beta=v))
                n = int(np.isfinite(d).sum())
                rows.append({"dataset": ds, "horizon": h, "loss": dec, "beta": v,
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
    R.missing = []
    return pd.DataFrame(rows)


def control_table(R: Results) -> pd.DataFrame:
    """AbsDBLoss control: % change in test MSE and MAE, paired by seed, for DBLoss vs ArctanLoss,
    AbsDBLoss vs ArctanLoss and DBLoss vs AbsDBLoss; beta = 0.5, and 0.8 where specs.CONTROL_EXTRA_BETA."""
    B, D, A = specs.BASELINE, specs.CONTROL_REFERENCE, specs.CONTROL_DECOMP
    comps = [(f"{D} vs {B}", D, B), (f"{A} vs {B}", A, B), (f"{D} vs {A}", D, A)]
    rows = []
    for ds, h in SETTINGS:
        for beta in [specs.DEFAULT_BETA] + [b for d_, h_, b in specs.CONTROL_EXTRA_BETA if (d_, h_) == (ds, h)]:
            def metric(loss, seed, m):
                r = R.find(Run(ds, h, loss, None if loss == B else beta, seed=seed), need_predictions=False)
                return np.nan if r is None else float(r[f"{m}_norm"])
            base = np.array([metric(B, s, "mse") for s in specs.SEEDS])
            noise = np.nanstd(base, ddof=1) / np.nanmean(base) * 100
            for name, new, old in comps:
                for m in ("mse", "mae"):
                    v = np.array([(metric(new, s, m) / metric(old, s, m) - 1) * 100 for s in specs.SEEDS])
                    t = paired_test(v)
                    rows.append({"dataset": ds, "horizon": h, "beta": beta, "comparison": name, "metric": m,
                                 "pct_mean": float(np.nanmean(v)), "ci_lo": t["ci_lo"], "ci_hi": t["ci_hi"],
                                 "t": t["t"], "p": t["p"], "pct_min": float(np.nanmin(v)),
                                 "pct_max": float(np.nanmax(v)), "seed_noise_pct": float(noise),
                                 "verdict": t["verdict"]})
    R.report_missing("AbsDBLoss control")
    return pd.DataFrame(rows)


def checkpoint_epoch_table(R: Results) -> pd.DataFrame:
    """Epoch kept by early stopping on validation MSE (the epoch of lowest validation MSE), per setting and
    loss at the default beta: median over seeds and number of runs whose best epoch is 1 or 2."""
    rows = []
    for ds, h in SETTINGS:
        for loss in [specs.BASELINE] + specs.DECOMPOSED_LOSSES + [specs.CONTROL_DECOMP]:
            beta = None if loss == specs.BASELINE else specs.DEFAULT_BETA
            ep = [r.ckpt_epoch for s in specs.SEEDS
                  if (r := find(R, ds, h, loss, beta, seed=s, need_validation=True)) is not None]
            ep = np.array(ep, dtype=float)
            rows.append({"dataset": ds, "horizon": h, "loss": loss, "beta": beta, "n_runs": len(ep),
                         "ckpt_epoch_median": np.median(ep) if len(ep) else np.nan,
                         "ckpt_epochs": " ".join(str(int(e)) for e in ep),
                         "n_best_within_2_epochs": int((ep <= 2).sum())})
    R.missing = []
    return pd.DataFrame(rows)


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
        "`fixed`: beta = 0.5; `selected`: beta chosen per seed on validation MSE. "
        "`ci_lo`/`ci_hi`: 95% interval of the mean change; `p`: two-sided paired t-test on the per-seed "
        f"% changes ({len(specs.SEEDS) - 1} degrees of freedom). A verdict is 'better'/'worse' if p < "
        f"{ALPHA_TEST}. `seed_noise_pct` = relative std of the baseline across seeds (for scale only).\n\n"
        "*Generated by `scripts/assess_losses.py`.*\n\n" + "\n".join(lines) + "\n")
    return cols


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def fig_headline(df: pd.DataFrame):
    """Fig. 3: % change in test MSE and MAE vs ArctanLoss, beta = 0.5: mean over seeds and its 95% interval."""
    plt = plot_style()
    labels = [setting_label(*s) for s in SETTINGS]
    fig, axes = plt.subplots(1, 2, figsize=(11, 0.55 * len(SETTINGS) + 1.6), sharey=True)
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
        ax.set_xlabel(f"% change vs {specs.BASELINE} (left = better)")
    axes[0].invert_yaxis()   # shared y-axis: invert once
    axes[0].legend(loc="lower left", fontsize="medium")
    fig.suptitle(f"Replacing xPatch's loss: change in test error (β = {specs.DEFAULT_BETA}, no tuning)", y=1.02)
    fig.tight_layout()
    save_figure(fig, "result_change_vs_xpatch_loss",
                f"Dot: mean of {len(specs.SEEDS)} seeds; line: 95% interval of the mean (paired t). α = {specs.ALPHA}.")


def fig_beta_sensitivity(tab: pd.DataFrame):
    """Fig. 4: heatmap of the mean % change in test MSE vs the baseline, settings x beta, one panel per loss.
    Colours are clipped at +/-CLIP % so small differences stay visible; every cell is labelled with its value."""
    plt = plot_style()
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
    CLIP = 5.0
    cmap = LinearSegmentedColormap.from_list("better_worse", [SERIES[0], "#ffffff", SERIES[1]])
    norm = TwoSlopeNorm(vmin=-CLIP, vcenter=0, vmax=CLIP)
    values = sorted(tab.beta.unique())
    rows = [setting_label(ds, h) for ds, h in SETTINGS]
    fig, axes = plt.subplots(1, len(specs.PAIRS), figsize=(8, 4.6), sharey=True)
    for ax, (base, dec) in zip(axes, specs.PAIRS):
        g = tab[tab.loss == dec]
        m = np.array([[g[(g.dataset == ds) & (g.horizon == h) & (g.beta == v)].pct_mse_mean.mean()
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
        ax.set_xlabel("β (seasonal weight)")
        ax.set_title(disp(dec))
        ax.grid(False)
        ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
        for k in range(len(specs.HORIZONS), len(rows), len(specs.HORIZONS)):   # separate datasets
            ax.axhline(k - 0.5, color="white", lw=4)
    fig.suptitle(f"Effect of β: % change in test MSE vs {disp(specs.BASELINE)}", y=1.02)
    fig.tight_layout()
    save_figure(fig, "result_beta_sensitivity",
                f"% change in test MSE vs {disp(specs.BASELINE)}, mean of {len(specs.SEEDS)} seeds; "
                f"blue = better, orange = worse (colour clipped at ±{CLIP:g}%).")


def fig_control(ctl: pd.DataFrame):
    """Fig. 6: % change in test MSE vs ArctanLoss of DBLoss and AbsDBLoss, per setting (and beta)."""
    plt = plot_style()
    B = specs.BASELINE
    g = ctl[(ctl.metric == "mse") & ctl.comparison.str.endswith(f"vs {B}")]
    rows = g[["dataset", "horizon", "beta"]].drop_duplicates().values.tolist()
    labels = [f"{d} H{h}" + ("" if np.isclose(b, specs.DEFAULT_BETA) else f", β = {b:g}") for d, h, b in rows]
    fig, ax = plt.subplots(figsize=(7.5, 0.5 * len(rows) + 1.4))
    lim = 0.0
    for j, loss in enumerate(CONTROL_COLOR):
        off = (j - 0.5) * 0.3
        for i, (d, h, b) in enumerate(rows):
            r = g[(g.dataset == d) & (g.horizon == h) & np.isclose(g.beta, b) & (g.comparison == f"{loss} vs {B}")]
            if r.empty:
                continue
            r = r.iloc[0]
            ax.plot([r.ci_lo, r.ci_hi], [i + off, i + off], color=CONTROL_COLOR[loss], lw=2, alpha=0.55)
            ax.plot(r.pct_mean, i + off, "o", color=CONTROL_COLOR[loss], ms=8, mec="white",
                    label=disp(loss) if i == 0 else None)
            left = r.pct_mean < 0                       # label outside the range, away from the zero line
            ax.annotate(f"{r.pct_mean:+.1f}%", (r.ci_lo if left else r.ci_hi, i + off),
                        xytext=(-5 if left else 5, 0), textcoords="offset points",
                        ha="right" if left else "left", va="center", fontsize="small", color="#191919")
            lim = max(lim, abs(r.ci_lo), abs(r.ci_hi))
    ax.axvline(0, color=C_BASE, lw=1.2)
    ax.set_xlim(-lim * 1.35 - 0.8, lim * 1.35 + 0.8)
    ax.set_yticks(range(len(rows)), labels)
    ax.grid(axis="y", visible=False)
    ax.invert_yaxis()
    ax.set_xlabel(f"% change in test MSE vs {disp(B)} (left = better)")
    ax.legend(loc="lower right", fontsize="medium")
    fig.suptitle("Decomposition with absolute vs squared seasonal error", y=1.0)
    fig.tight_layout()
    save_figure(fig, "result_control_absdbloss",
                f"AbsDBLoss = DBLoss with an absolute error on the seasonal part. Dot: mean of {len(specs.SEEDS)} "
                f"seeds; line: 95% interval of the mean (paired t). β = {specs.DEFAULT_BETA:g} unless stated.")


# ---------------------------------------------------------------------------
# README tables
# ---------------------------------------------------------------------------

README_START, README_END = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"
REPRO_START, REPRO_END = "<!-- REPRO:START -->", "<!-- REPRO:END -->"
PAPER_RESULTS = PROJECT_ROOT / "results" / "reference" / "xpatch_paper_results.csv"


def replace_block(start: str, end: str, block: str) -> bool:
    """Replace the text between two marker comments in README.md (no-op if absent)."""
    readme = PROJECT_ROOT / "README.md"
    text = readme.read_text()
    if start not in text or end not in text:
        return False
    a, b = text.index(start), text.index(end) + len(end)
    readme.write_text(text[:a] + start + "\n" + block + "\n" + end + text[b:])
    return True


def reproduction_table(df: pd.DataFrame) -> pd.DataFrame:
    """Tab. 2: our ArctanLoss baseline (mean and sd over seeds) next to the xPatch paper's reported results."""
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
    if out.empty:
        return out
    lines = ["| Dataset | Horizon | Paper MSE | Ours MSE | Δ | Paper MAE | Ours MAE | Δ |", "|" + "---|" * 8]
    for r in out.itertuples():
        lines.append(f"| {r.dataset} | {r.horizon} | {r.paper_mse:.3f} | {r.ours_mse_mean:.3f} ± {r.ours_mse_sd:.3f} | "
                     f"{r.diff_mse_pct:+.1f}% | {r.paper_mae:.3f} | {r.ours_mae_mean:.3f} ± {r.ours_mae_sd:.3f} | "
                     f"{r.diff_mae_pct:+.1f}% |")
    block = "\n".join([
        f"xPatch trained with its own loss (ArctanLoss), mean ± sd over seeds "
        f"{', '.join(map(str, specs.SEEDS))}, next to the results the xPatch paper reports under the TFB protocol.", "",
        *lines, "", "*Generated by `scripts/assess_losses.py` from `results/reference/xpatch_paper_results.csv`.*"])
    if replace_block(REPRO_START, REPRO_END, block):
        print("  updated the reproduction table in README.md")
    return out


def write_readme_table(df: pd.DataFrame, summ: pd.DataFrame):
    """Replace the block between the RESULTS markers in README.md with the beta = 0.5 results table."""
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
        f"Test error with β = {specs.DEFAULT_BETA} (no tuning), mean over seeds {', '.join(map(str, specs.SEEDS))}. "
        f"Δ is the change relative to {disp(specs.BASELINE)}; negative is better. "
        f"✓ / ✗: better / worse, two-sided paired t-test on the per-seed changes, p < {ALPHA_TEST}; "
        "unmarked: no significant difference. MSE and MAE are on standardized data.",
        "",
        *lines,
        "",
        "*Generated by `scripts/assess_losses.py`.*"])
    if replace_block(README_START, README_END, block):
        print("  updated the results table in README.md")


def main():
    """Build all tables and figures of the main comparison."""
    R = Results()
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    df = collect(R)
    summ = summarize(df)
    beta = sweep_table(R)
    sel = selection_table(R)
    ctl = control_table(R)
    df.to_csv(TAB_DIR / "assessment_per_seed.csv", index=False)
    summ.to_csv(TAB_DIR / "assessment_summary.csv", index=False)
    beta.to_csv(TAB_DIR / "assessment_beta.csv", index=False)
    sel.to_csv(TAB_DIR / "beta_selection.csv", index=False)
    ctl.to_csv(TAB_DIR / "control_absdbloss.csv", index=False)
    checkpoint_epoch_table(R).to_csv(TAB_DIR / "checkpoint_epochs.csv", index=False)
    cols = write_markdown(summ)
    write_readme_table(df, summ)
    reproduction_table(df)

    fig_headline(df)
    fig_beta_sensitivity(beta)
    fig_control(ctl)

    pd.set_option("display.width", 250)
    print(summ[cols].to_string(index=False))
    print("\nwrote results/assessment_summary.md, results/tables/{assessment_*,beta_selection,control_absdbloss,"
          "checkpoint_epochs,reproduction_vs_xpatch_paper}.csv and figures/result_{change_vs_xpatch_loss,"
          "beta_sensitivity,control_absdbloss}.*")


if __name__ == "__main__":
    main()

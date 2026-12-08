"""How the seasonal weight beta changes DBLoss's test error, split by speed.

The forecast error e = (forecast - truth) / training sd of each test window is split two ways.

  Bands (what each DBLoss term sees). With the EMA of the loss (alpha = 0.08, about 12 steps):
      slow band  EMA(e)        = EMA(forecast) - EMA(truth), the error of the trend term
      fast band  e - EMA(e)    the error of the seasonal term
  The two band MSEs do not add up to the total MSE (the bands are not orthogonal), so they are compared
  only across losses and beta, each with itself.

  Level / shape (adds up exactly): per window and channel,
      level  mean_t(e)^2,   shape  mean_t((e - mean_t e)^2),   MSE = level + shape.

Step 1 (the evidence): for every setting, beta and seed, each quantity of DBLoss against ArctanLoss
(same seed), with the decision rule of the main results (two-sided paired t-test on the per-seed %
changes, alpha = 0.05) and the 95% interval of the mean change.

Step 2 (illustration): for ILLUSTRATE settings, one window and channel, chosen by rule as the one
whose change in MSE from beta = 0.8 to beta = 0.2 (mean over seeds) is closest to the median change.
The seed shown is the one whose whole-test-set change is the median of the seeds. Forecast, slow part
and fast part, for each beta side by side; only beta changes.

Outputs:
  results/tables/band_errors.csv          per setting, beta, seed and loss: total, slow, fast, level, shape
  results/tables/band_change.csv          change of DBLoss vs ArctanLoss per quantity, 95% interval, paired t-test
  figures/result_beta_bands.{png,pdf}     slow- and fast-band change vs beta, every setting
  figures/result_beta_window_<ds>_H<h>.*  the step-2 window

    python scripts/band_analysis.py [--settings ETTh2:720 Exchange:96]
"""

import argparse
import gc
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from results_lib import PROJECT_ROOT, Results, paired_test  # noqa: E402
from experiments import specs  # noqa: E402
from experiments.specs import Run  # noqa: E402
from assess_losses import load_predictions  # noqa: E402
from window_analysis import raw_series, ema, _style, _save  # noqa: E402

TAB_DIR = PROJECT_ROOT / "results" / "tables"
LOSS = specs.BAND_LOSS
QUANTITIES = ["total", "slow", "fast", "level", "shape"]
ILLUSTRATE = [("Exchange", 96), ("ETTh2", 720)]
BETA_COLOR = {0.2: "#f47230", 0.5: "#7f7f7f", 0.8: "#257de0"}   # checked for CVD separation
ETT_CHANNELS = ["HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL", "OT"]


def run_of(ds, h, beta, seed):
    """Saved-forecast run of ArctanLoss (beta None) or DBLoss at beta."""
    loss = specs.BASELINE if beta is None else LOSS
    return Run(ds, h, loss, beta, seed=seed, need_predictions=True)


def errors(R, ds, h, beta, seed, sd):
    """Scaled forecast error [n, H, C] and truth of one run, or None if its forecasts are missing."""
    p = R.archive(run_of(ds, h, beta, seed))
    if p is None:
        print(f"  {ds} H{h} beta={beta} seed {seed}: forecasts missing")
        return None, None
    act, pred = load_predictions(p, h)
    return (pred - act) / sd, act / sd


def split(e):
    """The five quantities of one run, each a mean over windows, steps and channels; plus per-(window,
    channel) MSE [n, C] for the step-2 selection."""
    e = e.astype(np.float64)
    slow = ema(e, specs.ALPHA)
    m = e.mean(1, keepdims=True)
    out = {"total": float((e ** 2).mean()), "slow": float((slow ** 2).mean()),
           "fast": float(((e - slow) ** 2).mean()), "level": float((m ** 2).mean()),
           "shape": float(((e - m) ** 2).mean())}
    return out, (e ** 2).mean(1)


def setting_rows(R, ds, h):
    """Rows of band_errors.csv for one setting, and per-(window, channel) MSE per (beta, seed)."""
    _, _, sd = raw_series(ds)
    sd = sd.astype(np.float32)
    rows, win = [], {}
    for seed in specs.SEEDS:
        for beta in [None] + specs.BETAS:
            e, _ = errors(R, ds, h, beta, seed, sd)
            if e is None:
                continue
            q, w = split(e)
            rows.append({"dataset": ds, "horizon": h, "loss": specs.BASELINE if beta is None else LOSS,
                         "beta": beta, "seed": seed, **q})
            win[(beta, seed)] = w
            del e
            gc.collect()
    return rows, win


def change_table(err: pd.DataFrame) -> pd.DataFrame:
    """DBLoss vs ArctanLoss per quantity: % change of its own value (bands) and, for level and shape, also
    the change as % of ArctanLoss's total MSE, which sums to the total change."""
    out = []
    base = err[err.loss == specs.BASELINE].set_index(["dataset", "horizon", "seed"])
    cand = err[err.loss == LOSS]
    for (ds, h, beta), g in cand.groupby(["dataset", "horizon", "beta"]):
        b = base.loc[(ds, h)]
        g = g.set_index("seed")
        seeds = [s for s in g.index if s in b.index]
        if len(seeds) < len(specs.SEEDS):
            continue
        for q in QUANTITIES:
            bq, cq = b.loc[seeds, q].values, g.loc[seeds, q].values
            pct = 100 * (cq - bq) / bq
            noise = 100 * bq.std(ddof=1) / bq.mean()
            noise_c = 100 * cq.std(ddof=1) / cq.mean()
            t = paired_test(pct)
            row = {"dataset": ds, "horizon": h, "beta": beta, "quantity": q,
                   "pct_mean": pct.mean(), "ci_lo": t["ci_lo"], "ci_hi": t["ci_hi"], "t": t["t"], "p": t["p"],
                   "pct_min": pct.min(), "pct_max": pct.max(),
                   "seed_noise_pct": noise, "seed_noise_dbloss_pct": noise_c, "verdict": t["verdict"],
                   "share_of_total_mse_pct": np.nan}
            if q in ("level", "shape"):
                row["share_of_total_mse_pct"] = float(np.mean(100 * (cq - bq) / b.loc[seeds, "total"].values))
            out.append(row)
    return pd.DataFrame(out)


def fig_bands(chg: pd.DataFrame, settings):
    """Slow- and fast-band change vs ArctanLoss against beta, one panel per setting."""
    plt = _style()
    n = len(settings)
    cols = min(4, n)
    rows_ = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows_, cols, figsize=(3.3 * cols, 2.9 * rows_), squeeze=False)
    style = {"slow": ("#257de0", "slow band, EMA(e): trend term"),
             "fast": ("#f47230", "fast band, e − EMA(e): seasonal term"),
             "total": ("#191919", "total MSE")}
    for ax, (ds, h) in zip(axes.flat, settings):
        sub = chg[(chg.dataset == ds) & (chg.horizon == h)]
        for q, (c, lab) in style.items():
            s = sub[sub.quantity == q].sort_values("beta")
            if s.empty:
                continue
            ls = "--" if q == "total" else "-"
            ax.fill_between(s.beta, s.ci_lo, s.ci_hi, color=c, alpha=0.15, lw=0)
            ax.plot(s.beta, s.pct_mean, color=c, lw=2 if q != "total" else 1.4, ls=ls, marker="o", ms=4, label=lab)
        ax.axhline(0, color="#666666", lw=1)
        ax.set_title(f"{ds} H{h}")
        ax.set_xticks(specs.BETAS)
        ax.set_xlabel("β (seasonal weight)")
    for ax in axes.flat[n:]:
        ax.axis("off")
    for ax in axes[:, 0]:
        ax.set_ylabel(f"% change vs {specs.BASELINE}")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.04), fontsize="small")
    fig.tight_layout()
    _save(fig, "result_beta_bands",
          f"DBLoss vs {specs.BASELINE}, same seed. Line: mean of {len(specs.SEEDS)} seeds; band: 95% interval of the mean (paired t). "
          f"Each band's MSE is compared with itself; the two do not add up to the total.")
    plt.close(fig)


def fig_window(R, ds, h, win):
    """Step 2: one window and channel, chosen by rule, for each beta: forecast, slow part, fast part."""
    lo_b, hi_b = min(specs.BETAS), max(specs.BETAS)
    keys = [(b, s) for b in (lo_b, hi_b) for s in specs.SEEDS]
    if any(k not in win for k in keys):
        print(f"  {ds} H{h}: forecasts missing for the window figure - skipped")
        return None
    L = specs.arch_params(ds, h)["seq_len"]
    n_hist = min(L, max(48, h // 4))
    d = np.mean([win[(lo_b, s)] - win[(hi_b, s)] for s in specs.SEEDS], axis=0)   # [n, C]
    d[:n_hist] = np.nan                                                            # need a stretch of history
    med = np.nanmedian(d)
    k, ch = np.unravel_index(np.nanargmin(np.abs(d - med)), d.shape)
    whole = {s: float((win[(lo_b, s)] - win[(hi_b, s)]).mean()) for s in specs.SEEDS}
    seed = sorted(whole, key=whole.get)[len(whole) // 2]            # seed with the median whole-test-set change
    _, _, sd = raw_series(ds)
    sd = sd.astype(np.float32)
    names = ETT_CHANNELS if ds.startswith("ETT") else [str(i) for i in range(d.shape[1])]
    fc, truth = {}, None
    for b in specs.BETAS:
        e, act = errors(R, ds, h, b, seed, sd)
        if e is None:
            return None
        if truth is None:
            hist = act[k - n_hist:k, 0, ch].astype(np.float64)
            truth = act[k:k + 1, :, ch:ch + 1].astype(np.float64)
        fc[b] = truth + e[k:k + 1, :, ch:ch + 1].astype(np.float64)
        del e, act
        gc.collect()
    parts = lambda x: (x[0, :, 0], ema(x, specs.ALPHA)[0, :, 0], (x - ema(x, specs.ALPHA))[0, :, 0])
    T = parts(truth)
    plt = _style()
    fig, axes = plt.subplots(3, len(specs.BETAS), figsize=(4 * len(specs.BETAS), 7.6), sharey="row",
                             gridspec_kw={"height_ratios": [1.3, 1, 1]})
    x = np.arange(h)
    for j, b in enumerate(specs.BETAS):
        F = parts(fc[b])
        mse = ((F[0] - T[0]) ** 2).mean()
        for i, title in enumerate(["forecast", f"slow part, EMA (α = {specs.ALPHA:g})", "fast part"]):
            ax = axes[i, j]
            if i == 0:
                ax.plot(np.arange(-n_hist, 0), hist, color="#aaaaaa", lw=1.3, label="history")
            ax.plot(x, T[i], color="#191919", lw=1.6, ls="--", label="ground truth")
            ax.plot(x, F[i], color=BETA_COLOR[b], lw=2, label=f"DBLoss, β = {b:g}")
            ax.axvline(0, color="#cccccc", lw=1)
            err = ((F[i] - T[i]) ** 2).mean()
            ax.set_title(f"β = {b:g}: {title}\nMSE in this window {err:.3f}" if i else
                         f"β = {b:g}: {title}\nMSE in this window {mse:.3f}", fontsize="medium")
            if i == 0 and j == 0:
                ax.legend(fontsize="small", loc="best")
        axes[2, j].set_xlabel("time step (0 = forecast start)")
    for i in range(3):
        axes[i, 0].set_ylabel(f"{names[ch]} (scaled)")
    fig.suptitle(f"{ds} H = {h}: one test window, DBLoss at three seasonal weights", y=1.0)
    fig.tight_layout()
    _save(fig, f"result_beta_window_{ds}_H{h}",
          f"Window {k} of {d.shape[0]}, channel {names[ch]}, seed {seed} (median whole-test-set change of the seeds). Chosen by rule: change in MSE from "
          f"β = {hi_b:g} to β = {lo_b:g} (mean of {len(specs.SEEDS)} seeds) closest to the median over all "
          f"windows and channels ({med:+.4f}).\nIllustration only; the evidence is the whole-test-set split.")
    plt.close(fig)
    return {"dataset": ds, "horizon": h, "window": int(k), "channel": names[ch], "seed": seed,
            "median_change": float(med), "window_change": float(d[k, ch])}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--settings", nargs="*", help="DATASET:HORIZON, default all")
    args = ap.parse_args()
    settings = ([(s.split(":")[0], int(s.split(":")[1])) for s in args.settings] if args.settings
                else [(ds, h) for ds in specs.DATASETS for h in specs.HORIZONS])
    R = Results()
    rows, picks = [], []
    for ds, h in settings:
        r, win = setting_rows(R, ds, h)
        rows += r
        if (ds, h) in ILLUSTRATE:
            p = fig_window(R, ds, h, win)
            if p:
                picks.append(p)
        del win
        gc.collect()
        print(f"  {ds} H{h} done")
    err = pd.DataFrame(rows)
    chg = change_table(err)
    suffix = "" if not args.settings else "_" + "_".join(f"{d}{h}" for d, h in settings)
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    err.to_csv(TAB_DIR / f"band_errors{suffix}.csv", index=False)
    chg.to_csv(TAB_DIR / f"band_change{suffix}.csv", index=False)
    if picks:
        pd.DataFrame(picks).to_csv(TAB_DIR / f"band_windows{suffix}.csv", index=False)
    if not args.settings:
        fig_bands(chg, settings)
    with pd.option_context("display.width", 200, "display.max_rows", 500):
        print(chg.round(2).to_string(index=False))


if __name__ == "__main__":
    main()

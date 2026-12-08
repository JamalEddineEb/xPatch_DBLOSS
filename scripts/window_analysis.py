#!/usr/bin/env python3
"""Where does DBLoss gain? A per-window test against a seed-noise null.

    python scripts/index_results.py && python scripts/window_analysis.py [--settings ETTm1:720 ...]

For every setting, seed and test window (and channel) we compute
    dMSE = MSE(DBLoss, beta = 0.5) - MSE(ArctanLoss)       (negative = DBLoss better)
and relate it to features of the window, each standing for one hypothesis:

  feature             uses the future?  hypothesis
  level_change        yes   DBLoss gains when the series rises (or falls)
  end_jump            no    DBLoss is less anchored to a spike at the end of the history
  offset              no    DBLoss gains when the window sits away from the training level
  seasonal_strength   no    DBLoss gains on windows with a clear fast cycle
  volatility          no    DBLoss gains on noisy (or calm) windows
  difficulty          -     DBLoss gains on windows that are hard for both losses
  position            no    DBLoss gains late (or early) in the test period (drift)

Definitions, all in units of the per-channel training standard deviation (the scale of the
benchmark's normalized MSE) and relative to the training mean. m24 = mean of the last 24 history
values; the history is the model's look-back window (seq_len steps).
  level_change      = mean(future) - m24
  end_jump          = last history value - m24
  offset            = m24
  seasonal_strength = var(history - EMA_0.08(history)) / var(history)   (EMA as in DBLoss)
  volatility        = std of the first differences of the history
  difficulty        = log of the mean of the two compared runs' window MSE (symmetric in the two
                      runs, so it is not biased towards either; the baseline's error alone would be)
  position          = window index / number of windows

Null. The same analysis is run on pairs of runs that differ only in the seed: ArctanLoss seed s'
minus ArctanLoss seed s, and the same for DBLoss (6 pairs). Any link a feature has with these
differences is produced by training randomness alone.

Regression. Per pair, dMSE of every window and channel is regressed jointly on the standardized
features, with one intercept per channel. Coefficients are reported in % of the baseline's mean
MSE per standard deviation of the feature. Consecutive windows overlap, so intervals come from a
moving-block bootstrap over windows (all channels of a window kept together, 1000 replicates,
one fixed random stream per comparison). The
block length is one more than the last lag at which the autocorrelation of the channel-mean
dMSE is still at least 0.1 (not the first lag below it: the errors follow the daily cycle), capped at n_windows / 10 so that there are at least 10 blocks; settings where the cap binds
are flagged, since their windows carry less independent information than their number suggests.

Rule, fixed before looking at the results. A feature is linked to DBLoss's change in a setting if
  (i) its 95% bootstrap interval excludes zero, with the same sign, for all three seeds, and
  (ii) the mean of its three real coefficients exceeds in absolute value the largest absolute
       coefficient among the six null pairs.

Deciles. For each feature, windows x channels are split into deciles and each decile's sum of
seed-averaged dMSE is reported as a % of the baseline's total MSE, so the ten deciles add up to the
overall % change. The same is computed for the null pairs.

Bias. Mean signed error (forecast - truth) of each run, over all windows, steps and channels.

Control. Everything above is also run for AbsDBLoss (DBLoss with an absolute instead of a squared
error on the seasonal part, beta = 0.5), so DBLoss vs AbsDBLoss isolates the squared error and
AbsDBLoss vs ArctanLoss the decomposition. In addition:
  control table   test MSE/MAE change of DBLoss and AbsDBLoss vs ArctanLoss and DBLoss vs AbsDBLoss,
                  paired by seed, with the decision rule of the main assessment (same sign on every
                  seed and mean beyond twice the relative sd of ArctanLoss across seeds); beta = 0.5
                  everywhere and 0.8 where AbsDBLoss was also run at 0.8 (specs.CONTROL_EXTRA_BETA).
  offset          shift = per-channel mean of (forecast - ArctanLoss forecast) over all windows and
                  steps; the MSE change is recomputed with that shift removed, which shows how much
                  of a gain is a constant level offset.
  signed error by decile of the true level change, per loss.

Outputs: results/tables/window_{regression,verdict,deciles,blocks,bias,offset,signed_error}.csv,
results/tables/control_absdbloss.csv, figures/result_control_absdbloss.*, figures/result_offset_by_decile.*
"""

import argparse
import gc
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from results_lib import PROJECT_ROOT, Results, paired_test  # noqa: E402
from experiments import specs  # noqa: E402
from experiments.specs import Run  # noqa: E402
from assess_losses import load_predictions  # noqa: E402

TAB_DIR = PROJECT_ROOT / "results" / "tables"
FIG_DIR = PROJECT_ROOT / "figures"
CANDIDATES = [specs.WINDOW_LOSS, specs.CONTROL_DECOMP]          # each compared with the baseline, beta 0.5
LOSS_COLOR = {specs.WINDOW_LOSS: "#257de0", specs.CONTROL_DECOMP: "#f47230"}   # checked for CVD separation
FEATURES = ["level_change", "end_jump", "offset", "seasonal_strength", "volatility", "difficulty", "position"]
N_BOOT, N_DECILES, M_RECENT, ACF_CUT = 1000, 10, 24, 0.1


def raw_series(ds: str):
    """(series [T, C], train mean, train std, test start index) on the benchmark's split."""
    from ts_benchmark.data.utils import read_data
    data_dir = PROJECT_ROOT / "dataset" / "forecasting"
    cfg = json.loads((PROJECT_ROOT / "config" / "rolling_forecast_config.json").read_text())
    args = cfg["evaluation_config"]["strategy_args"]
    name = f"{ds}.csv"
    meta = pd.read_csv(data_dir / "FORECAST_META.csv").set_index("file_name")
    tv = int(args["tv_ratio"] * int(meta.loc[name, "length"]))
    ratios = args["train_ratio_in_tv"]
    train = int(tv * ratios.get(name, ratios["__default__"]))
    X = read_data(str(data_dir / name)).values.astype(np.float64)
    tr = pd.DataFrame(X[:train])
    return X, tr.mean().values, tr.std().values          # pandas std, as in assess_losses.eval_scale


def locate(X: np.ndarray, act: np.ndarray) -> int:
    """Index in X of the first forecast step of test window 0; checks the windows are stride-1."""
    hit = np.where(np.all(np.isclose(X, act[0, 0]), axis=1))[0]
    n = act.shape[0]
    for s in hit:
        if s + n <= len(X) and np.allclose(X[s:s + n], act[:, 0]):
            return int(s)
    raise ValueError("saved test windows not found in the raw series")


def ema(x: np.ndarray, alpha: float) -> np.ndarray:
    """EMA along axis 1 of [n, L, C]: T_1 = x_1, T_t = alpha x_t + (1 - alpha) T_{t-1} (as DBLoss)."""
    out = np.empty_like(x)
    out[:, 0] = x[:, 0]
    for t in range(1, x.shape[1]):
        out[:, t] = alpha * x[:, t] + (1 - alpha) * out[:, t - 1]
    return out


def history_features(z: np.ndarray, start: int, n: int, h: int, L: int) -> dict:
    """Window features that need no forecast, each [n, C]. z is the series in training-sd units."""
    from numpy.lib.stride_tricks import sliding_window_view
    t0 = start + np.arange(n)                                   # first forecast step of each window
    if t0[0] - L < 0:
        raise ValueError("look-back reaches before the start of the series")
    cs = np.vstack([np.zeros((1, z.shape[1])), np.cumsum(z, 0)])
    m24 = (cs[t0] - cs[t0 - M_RECENT]) / M_RECENT
    fut = (cs[t0 + h] - cs[t0]) / h
    hist = sliding_window_view(z, L, axis=0)[t0 - L]            # [n, C, L], a view
    hist = np.ascontiguousarray(np.moveaxis(hist, 2, 1))        # [n, L, C]
    seas = hist - ema(hist, specs.ALPHA)
    f = {"level_change": fut - m24,
         "end_jump": z[t0 - 1] - m24,
         "offset": m24,
         "seasonal_strength": seas.var(1) / np.maximum(hist.var(1), 1e-12),
         "volatility": np.diff(hist, axis=1).std(1),
         "position": np.broadcast_to((np.arange(n) / n)[:, None], m24.shape).copy()}
    del hist, seas
    return f


def load_setting(R: Results, ds: str, h: int):
    """Per-window MSE and mean signed error [n, C] of every run, run-level bias rows, history features."""
    X, mu, sd = raw_series(ds)
    z = (X - mu) / sd
    L = specs.arch_params(ds, h)["seq_len"]
    win_mse, win_err, bias, feats, act0 = {}, {}, [], None, None
    for seed in specs.SEEDS:
        for loss in [specs.BASELINE] + CANDIDATES:
            run = Run(ds, h, loss, None if loss == specs.BASELINE else specs.WINDOW_BETA, seed=seed,
                      need_predictions=True)
            p = R.archive(run)
            if p is None:
                print(f"  {ds} H{h}: missing {run.label()} seed {seed}")
                continue
            act, pred = load_predictions(p, h)
            if act0 is None:
                start = locate(X, act)
                act0 = act[::97, ::31].copy()
                feats = history_features(z, start, act.shape[0], h, L)
            elif not np.allclose(act[::97, ::31], act0):
                raise ValueError(f"{ds} H{h}: test windows differ between runs")
            err = (pred - act) / sd.astype(np.float32)
            win_mse[(loss, seed)] = (err ** 2).mean(1).astype(np.float64)
            win_err[(loss, seed)] = err.mean(1).astype(np.float64)
            bias.append({"dataset": ds, "horizon": h, "loss": loss, "seed": seed,
                         "mean_signed_error": float(err.mean()),
                         "mean_signed_error_target": float(err[..., -1].mean()),
                         "share_channels_below": float((err.mean((0, 1)) < 0).mean()),
                         "mse": float((err ** 2).mean())})
            del act, pred, err
            gc.collect()
    return win_mse, win_err, bias, feats


def block_length(d: np.ndarray, n: int):
    """One more than the last lag (up to the cap) at which the autocorrelation of the channel-mean
    series d is still at least ACF_CUT. Not the first lag below it: window errors follow the daily
    cycle, so the autocorrelation dips and comes back (ETTh1 H720: 0.08 at lag 5, 0.68 at lag 24)."""
    x = d.mean(1) - d.mean()
    v = (x * x).sum()
    cap = max(1, n // 10)
    acf = np.array([(x[:-lag] * x[lag:]).sum() / v for lag in range(1, cap + 1)])
    above = np.nonzero(acf >= ACF_CUT)[0]
    b = 1 if len(above) == 0 else int(above[-1]) + 2
    return (cap, True) if b > cap else (b, False)


def design(feats: dict, C: int, n: int) -> np.ndarray:
    """[n*C, C + F] matrix: one intercept per channel, then the standardized features."""
    cols = [np.kron(np.ones((n, 1)), np.eye(C))]
    for f in FEATURES:
        v = feats[f].ravel()
        cols.append(((v - v.mean()) / v.std())[:, None])
    return np.hstack(cols)


def fit(Xd: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.linalg.lstsq(Xd, y, rcond=None)[0]


def regress(d: np.ndarray, diff_feat: np.ndarray, feats: dict, scale: float, b: int, key: str):
    """Coefficients (in % of the baseline's mean MSE per sd) and block-bootstrap 95% intervals.

    The bootstrap has its own random stream per comparison (seeded from `key`), so a result does not
    depend on which other comparisons were run before it."""
    import zlib
    rng = np.random.default_rng(zlib.crc32(key.encode()))
    n, C = d.shape
    f = dict(feats, difficulty=np.log(diff_feat))
    Xd = design(f, C, n)
    y = d.ravel()
    coef = fit(Xd, y)[C:] / scale * 100
    n_blocks = int(np.ceil(n / b))
    boots = np.empty((N_BOOT, len(FEATURES)))
    Xr, yr = Xd.reshape(n, C, -1), y.reshape(n, C)
    for i in range(N_BOOT):
        starts = rng.integers(0, n - b + 1, n_blocks)
        idx = (starts[:, None] + np.arange(b)).ravel()[:n]
        boots[i] = fit(Xr[idx].reshape(n * C, -1), yr[idx].ravel())[C:] / scale * 100
    lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
    return coef, lo, hi


def deciles(d: np.ndarray, diff_feat: np.ndarray, feats: dict, total_base: float):
    """Each decile's sum of d, as % of the baseline's total MSE, and win rate; per feature."""
    f = dict(feats, difficulty=np.log(diff_feat))
    rows = []
    for name in FEATURES:
        q = pd.qcut(f[name].ravel(), N_DECILES, labels=False, duplicates="drop")
        t = pd.DataFrame({"q": q, "d": d.ravel(), "v": f[name].ravel()})
        g = t.groupby("q").agg(feature_mean=("v", "mean"), d_sum=("d", "sum"),
                               win_rate=("d", lambda x: float((x < 0).mean())))
        g["contribution_pct"] = g.d_sum / total_base * 100
        rows.append(g.drop(columns="d_sum").reset_index().rename(columns={"q": "decile"}).assign(feature=name))
    return pd.concat(rows, ignore_index=True)


def offset_rows(win_mse, win_err, ds, h, seeds):
    """Per seed and candidate: mean shift vs the baseline, and the MSE change with and without it.

    With e the error and s_c the per-channel shift, mean((e - s_c)^2) = mean(e^2) - 2 s_c mean(e) + s_c^2,
    so the per-window means are enough."""
    B, rows = specs.BASELINE, []
    for seed in seeds:
        base = win_mse[(B, seed)].mean()
        for loss in CANDIDATES:
            if (loss, seed) not in win_mse:
                continue
            e_c = win_err[(loss, seed)].mean(0)                       # per-channel mean error
            shift = e_c - win_err[(B, seed)].mean(0)                  # = mean(forecast - baseline forecast)
            mse_c = win_mse[(loss, seed)].mean(0)
            no_shift = (mse_c - 2 * shift * e_c + shift ** 2).mean()
            rows.append({"dataset": ds, "horizon": h, "seed": seed, "loss": loss,
                         "mean_shift": float(shift.mean()), "mean_signed_error": float(e_c.mean()),
                         "mse_pct": float((mse_c.mean() / base - 1) * 100),
                         "mse_without_shift_pct": float((no_shift / base - 1) * 100)})
    return rows


def signed_error_rows(win_err, feats, ds, h, seeds):
    """Mean signed error per decile of the true level change, per loss and seed."""
    q = pd.qcut(feats["level_change"].ravel(), N_DECILES, labels=False)
    lc = feats["level_change"].ravel()
    rows = []
    for (loss, seed), e in win_err.items():
        if seed not in seeds:
            continue
        g = pd.DataFrame({"q": q, "e": e.ravel(), "lc": lc}).groupby("q").agg(
            signed_error=("e", "mean"), level_change=("lc", "mean"))
        rows += [{"dataset": ds, "horizon": h, "loss": loss, "seed": seed, "decile": int(k),
                  "level_change": r.level_change, "signed_error": r.signed_error} for k, r in g.iterrows()]
    return rows


def analyse(R: Results, ds: str, h: int):
    """All per-window tables for one setting, for every candidate loss."""
    win_mse, win_err, bias, feats = load_setting(R, ds, h)
    B = specs.BASELINE
    out = {"reg": [], "dec": [], "blocks": [], "bias": bias, "offset": [], "signed": []}
    all_seeds = [s for s in specs.SEEDS if (B, s) in win_mse]
    out["offset"] = offset_rows(win_mse, win_err, ds, h, all_seeds)
    out["signed"] = signed_error_rows(win_err, feats, ds, h, all_seeds)
    scale = np.mean([win_mse[(B, s)].mean() for s in all_seeds])          # baseline mean MSE
    total_base = np.mean([win_mse[(B, s)].sum() for s in all_seeds])
    for D in CANDIDATES:
        seeds = [s for s in all_seeds if (D, s) in win_mse]
        if len(seeds) < 2:
            print(f"  {ds} H{h} {D}: fewer than two complete seeds - skipped")
            continue
        n, C = win_mse[(B, seeds[0])].shape
        pairs = [("real", D, B, s, s) for s in seeds]
        for loss in (B, D):
            pairs += [("seed_null", loss, loss, s2, s1) for s1, s2 in zip(seeds, seeds[1:] + seeds[:1])]
        b, capped = block_length(win_mse[(D, seeds[0])] - win_mse[(B, seeds[0])], n)
        out["blocks"].append({"dataset": ds, "horizon": h, "candidate": D, "n_windows": n, "channels": C,
                              "block_length": b, "n_blocks": int(np.ceil(n / b)), "cap_binds": capped,
                              "seeds": len(seeds)})
        print(f"  {ds} H{h} {D}: {n} windows x {C} channels, block length {b}{' (capped)' if capped else ''}",
              flush=True)
        for kind, la, lb, sa, sb in pairs:
            d = win_mse[(la, sa)] - win_mse[(lb, sb)]
            tag = f"{la}[{sa}] - {lb}[{sb}]"
            coef, lo, hi = regress(d, (win_mse[(la, sa)] + win_mse[(lb, sb)]) / 2, feats, scale, b,
                                   key=f"{ds} {h} {D} {tag}")
            out["reg"] += [{"dataset": ds, "horizon": h, "candidate": D, "kind": kind,
                            "pair": f"{la}[{sa}] - {lb}[{sb}]", "feature": f, "coef_pct_per_sd": c,
                            "ci_lo": l, "ci_hi": u, "overall_pct": d.mean() / scale * 100}
                           for f, c, l, u in zip(FEATURES, coef, lo, hi)]
        # deciles: real = seed-averaged dMSE; seed_null = each null pair
        d_real = np.mean([win_mse[(D, s)] - win_mse[(B, s)] for s in seeds], 0)
        mean_diff = np.mean([(win_mse[(D, s)] + win_mse[(B, s)]) / 2 for s in seeds], 0)
        dec = [deciles(d_real, mean_diff, feats, total_base).assign(kind="real", pair=f"{D} - {B}, seed mean")]
        for kind, la, lb, sa, sb in pairs:
            if kind == "seed_null":
                d = win_mse[(la, sa)] - win_mse[(lb, sb)]
                dec.append(deciles(d, (win_mse[(la, sa)] + win_mse[(lb, sb)]) / 2, feats, total_base)
                           .assign(kind="seed_null", pair=f"{la}[{sa}] - {lb}[{sb}]"))
        out["dec"].append(pd.concat(dec, ignore_index=True).assign(dataset=ds, horizon=h, candidate=D))
    return out


def verdicts(reg: pd.DataFrame) -> pd.DataFrame:
    """Apply the rule of the module docstring to every setting, candidate and feature."""
    rows = []
    for (ds, h, cand, f), g in reg.groupby(["dataset", "horizon", "candidate", "feature"], sort=False):
        real, null = g[g.kind == "real"], g[g.kind == "seed_null"]
        excl = (real.ci_lo > 0) | (real.ci_hi < 0)
        signs = np.sign(real.coef_pct_per_sd)
        same_sign_ci = bool(excl.all() and (signs == signs.iloc[0]).all())
        mean_real = real.coef_pct_per_sd.mean()
        max_null = null.coef_pct_per_sd.abs().max()
        rows.append({"dataset": ds, "horizon": h, "candidate": cand, "feature": f, "real_mean": mean_real,
                     "real_min": real.coef_pct_per_sd.min(), "real_max": real.coef_pct_per_sd.max(),
                     "null_max_abs": max_null, "ci_excludes_0_all_seeds": same_sign_ci,
                     "beyond_null": bool(abs(mean_real) > max_null),
                     "linked": bool(same_sign_ci and abs(mean_real) > max_null)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Control table (from the index) and figures
# ---------------------------------------------------------------------------

def control_table(R: Results) -> pd.DataFrame:
    """% change in test MSE and MAE, paired by seed, for the three comparisons of the control."""
    B, D, A = specs.BASELINE, specs.WINDOW_LOSS, specs.CONTROL_DECOMP
    comps = [(f"{D} vs {B}", D, B), (f"{A} vs {B}", A, B), (f"{D} vs {A}", D, A)]
    rows = []
    for ds in specs.DATASETS:
        for h in specs.HORIZONS:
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
    return pd.DataFrame(rows)


def _style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.size": 9.5, "axes.titlesize": 10.5, "axes.titleweight": "bold",
        "axes.edgecolor": "#999999", "axes.labelcolor": "#666666", "xtick.color": "#666666",
        "ytick.color": "#666666", "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.color": "#e6e6e6", "axes.axisbelow": True, "legend.frameon": False,
        "savefig.dpi": 300, "savefig.bbox": "tight"})
    return plt


def _save(fig, name, note):
    fig.text(0.01, -0.02, note, fontsize="small", color="#666666", ha="left", va="top")
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"{name}.{ext}")


def fig_control(ctl: pd.DataFrame):
    """% change in test MSE vs ArctanLoss of DBLoss and AbsDBLoss, per setting (and beta)."""
    plt = _style()
    B = specs.BASELINE
    g = ctl[(ctl.metric == "mse") & ctl.comparison.str.endswith(f"vs {B}")]
    rows = g[["dataset", "horizon", "beta"]].drop_duplicates().values.tolist()
    labels = [f"{d} H{h}" + ("" if np.isclose(b, specs.DEFAULT_BETA) else f", β = {b:g}") for d, h, b in rows]
    fig, ax = plt.subplots(figsize=(7.5, 0.5 * len(rows) + 1.4))
    lim = 0.0
    for j, loss in enumerate(CANDIDATES):
        off = (j - 0.5) * 0.3
        for i, (d, h, b) in enumerate(rows):
            r = g[(g.dataset == d) & (g.horizon == h) & np.isclose(g.beta, b) & (g.comparison == f"{loss} vs {B}")]
            if r.empty:
                continue
            r = r.iloc[0]
            ax.plot([r.ci_lo, r.ci_hi], [i + off, i + off], color=LOSS_COLOR[loss], lw=2, alpha=0.55)
            ax.plot(r.pct_mean, i + off, "o", color=LOSS_COLOR[loss], ms=8, mec="white",
                    label=specs.DISPLAY.get(loss, loss) if i == 0 else None)
            left = r.pct_mean < 0                       # label outside the range, away from the zero line
            ax.annotate(f"{r.pct_mean:+.1f}%", (r.ci_lo if left else r.ci_hi, i + off),
                        xytext=(-5 if left else 5, 0), textcoords="offset points",
                        ha="right" if left else "left", va="center", fontsize="small", color="#191919")
            lim = max(lim, abs(r.ci_lo), abs(r.ci_hi))
    ax.axvline(0, color="#666666", lw=1.2)
    ax.set_xlim(-lim * 1.35 - 0.8, lim * 1.35 + 0.8)
    ax.set_yticks(range(len(rows)), labels)
    ax.grid(axis="y", visible=False)
    ax.invert_yaxis()
    ax.set_xlabel(f"% change in test MSE vs {specs.DISPLAY.get(B, B)} (left = better)")
    ax.legend(loc="lower right", fontsize="medium")
    fig.suptitle("Decomposition with absolute vs squared seasonal error", y=1.0)
    fig.tight_layout()
    _save(fig, "result_control_absdbloss",
          f"AbsDBLoss = DBLoss with an absolute error on the seasonal part. Dot: mean of {len(specs.SEEDS)} seeds; "
          f"line: 95% interval of the mean (paired t). β = {specs.DEFAULT_BETA:g} unless stated.")
    plt.close(fig)


OFFSET_SETTINGS = [("ETTh1", 96), ("ETTh1", 720), ("ETTh2", 720), ("ETTm1", 96), ("ETTm1", 720)]


def fig_offset(signed: pd.DataFrame):
    """Forecast minus ArctanLoss forecast, per decile of the true level change (window means)."""
    plt = _style()
    B = specs.BASELINE
    p = signed.pivot_table(index=["dataset", "horizon", "seed", "decile"], columns="loss", values="signed_error")
    fig, axes = plt.subplots(1, len(OFFSET_SETTINGS), figsize=(13, 3.2), sharey=True)
    for ax, (ds, h) in zip(axes, OFFSET_SETTINGS):
        if (ds, h) not in p.index.droplevel([2, 3]):
            continue
        sub = p.loc[(ds, h)]
        for loss in CANDIDATES:
            gap = (sub[loss] - sub[B]).unstack("seed")                  # [decile, seed]
            x = gap.index.values + 1
            ax.fill_between(x, gap.min(1), gap.max(1), color=LOSS_COLOR[loss], alpha=0.18, lw=0)
            ax.plot(x, gap.mean(1), color=LOSS_COLOR[loss], lw=2, marker="o", ms=4,
                    label=specs.DISPLAY.get(loss, loss))
        ax.axhline(0, color="#666666", lw=1.2)
        ax.set_title(f"{ds} H{h}")
        ax.set_xticks([1, 5, 10], ["largest\nfalls", "5", "largest\nrises"])
        ax.set_xlabel("decile of true level change")
    axes[0].set_ylabel(f"forecast − {B} forecast\n(training-sd units)")
    axes[0].legend(loc="upper left", fontsize="small")
    fig.suptitle("How far each loss shifts the forecast relative to ArctanLoss (β = 0.5)", y=1.03)
    fig.tight_layout()
    _save(fig, "result_offset_by_decile",
          f"Mean over windows and channels of the window-mean difference between forecasts. Line: mean of "
          f"{len(specs.SEEDS)} seeds; band: range. A flat line is a constant offset.")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--settings", nargs="*", help="DATASET:HORIZON, default all")
    args = ap.parse_args()
    settings = ([(s.split(":")[0], int(s.split(":")[1])) for s in args.settings] if args.settings
                else [(ds, h) for ds in specs.DATASETS for h in specs.HORIZONS])
    R = Results()
    acc = {k: [] for k in ("reg", "dec", "blocks", "bias", "offset", "signed")}
    for ds, h in settings:
        out = analyse(R, ds, h)
        for k in acc:
            acc[k] += out[k]
        gc.collect()
    suffix = "" if not args.settings else "_" + "_".join(f"{d}{h}" for d, h in settings)
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(acc["bias"]).to_csv(TAB_DIR / f"window_bias{suffix}.csv", index=False)
    pd.DataFrame(acc["offset"]).to_csv(TAB_DIR / f"window_offset{suffix}.csv", index=False)
    signed = pd.DataFrame(acc["signed"])
    signed.to_csv(TAB_DIR / f"window_signed_error{suffix}.csv", index=False)
    ctl = control_table(R)
    ctl.to_csv(TAB_DIR / "control_absdbloss.csv", index=False)
    fig_control(ctl)
    if not suffix:
        fig_offset(signed)
    if not acc["reg"]:
        return
    reg = pd.DataFrame(acc["reg"])
    reg.to_csv(TAB_DIR / f"window_regression{suffix}.csv", index=False)
    v = verdicts(reg)
    v.to_csv(TAB_DIR / f"window_verdict{suffix}.csv", index=False)
    pd.concat(acc["dec"], ignore_index=True).to_csv(TAB_DIR / f"window_deciles{suffix}.csv", index=False)
    pd.DataFrame(acc["blocks"]).to_csv(TAB_DIR / f"window_blocks{suffix}.csv", index=False)
    with pd.option_context("display.width", 220, "display.max_rows", 300):
        print(pd.DataFrame(acc["blocks"]).to_string(index=False))
        print(v[v.linked].round(3).to_string(index=False))
        print(ctl[ctl.metric == "mse"].round(2).to_string(index=False))
        print(pd.DataFrame(acc["offset"]).groupby(["dataset", "horizon", "loss"]).mean(numeric_only=True)
              .round(3).to_string())


if __name__ == "__main__":
    main()

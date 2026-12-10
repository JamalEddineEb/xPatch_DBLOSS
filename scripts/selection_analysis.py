"""Checkpoint selection on a model's own loss vs on validation MSE.

The value of DBLoss (and of AbsDBLoss and ArctanDBLoss) equals its seasonal term alone, because the
trend term is rescaled to it with a stop-gradient factor. Early stopping on that value, TFB's default,
ignores the trend. The selection rule does not change training (same seed, same LR schedule), only when
to stop and which epoch to keep, so the epoch own-loss early stopping would keep can be read off the
per-epoch validation log of every validation-MSE run, whenever that rule would have stopped within the
logged epochs (its best epoch followed by `patience` epochs without improvement).

  1. gaps (every configuration): validation MSE at the epoch own-loss selection keeps, relative to the
     lowest validation MSE of the run, from the validation-MSE runs' logs.
  2. test cost (specs.SELECTION_CHECK, rerun with own-loss selection): test MSE under each rule, and the
     change vs ArctanLoss selected by the same rule. The reruns also check the reconstruction: their kept
     epoch must equal the one read off the validation-MSE run's log.

Needs the per-epoch validation logs of the runs (result/runs/.../diagnostics/*.json), not the forecasts.

Outputs (labels of report/report.tex in brackets)
  results/tables/selection_gaps.csv           per configuration: determinable seeds, gap per seed, mean, max
  results/tables/selection_test.csv           per SELECTION_CHECK configuration and seed: both rules  [tab:selection]
  results/tables/selection_test_summary.csv   mean change and paired t-test per configuration          [tab:selection]
  figures/result_selection_example.{png,pdf}  validation loss and MSE per epoch, largest-gap configuration  [fig:selection]

    python scripts/index_results.py && python scripts/selection_analysis.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from results_lib import PROJECT_ROOT, TAB_DIR, Results, paired_test, pct, plot_style, save_figure  # noqa: E402
from experiments import specs  # noqa: E402
from experiments.specs import Run  # noqa: E402

C_LOSS, C_MSE = "#f47230", "#257de0"   # checked for CVD separation


def history(R: Results, run: Run):
    """Per-epoch validation log of a run, or None."""
    r = R.find(run, need_predictions=False)
    if r is None:
        return None
    diags = sorted((PROJECT_ROOT / r.path).parent.joinpath("diagnostics").glob("*.json"))
    return json.loads(diags[0].read_text()) if diags else None


def early_stop(values, patience):
    """Epoch index EarlyStopping keeps on `values` (ties count as improvements, as in
    ts_benchmark.baselines.utils.EarlyStopping), and whether it would have stopped within the log."""
    best, kept, count = np.inf, None, 0
    for i, v in enumerate(values):
        if v <= best:
            best, kept, count = v, i, 0
        else:
            count += 1
            if count >= patience:
                return kept, True
    return kept, False


def configurations():
    """(loss, beta) of every configuration of the design."""
    out = [(specs.BASELINE, None)]
    out += [(d, b) for d in specs.DECOMPOSED_LOSSES for b in specs.BETAS]
    out += sorted({(specs.CONTROL_DECOMP, r.beta) for r in specs.control_runs()})
    return out


def gap_table(R: Results) -> pd.DataFrame:
    rows = []
    for ds in specs.DATASETS:
        for h in specs.HORIZONS:
            for loss, beta in configurations():
                gaps, epochs = {}, {}
                for s in specs.SEEDS:
                    hist = history(R, Run(ds, h, loss, beta, seed=s))
                    if hist is None:
                        continue
                    k, stopped = early_stop([e["val_loss"] for e in hist], PATIENCE)
                    if stopped:
                        m = np.array([e["val_global_mse"] for e in hist])
                        gaps[s] = pct(m[k], m.min())
                        epochs[s] = (k + 1, int(np.flatnonzero(m == m.min())[-1]) + 1)
                R.missing = []
                g = list(gaps.values())
                rows.append({"dataset": ds, "horizon": h, "loss": loss, "beta": beta,
                             "n_determinable": len(g),
                             "gap_pct_per_seed": " ".join(f"{s}:{v:.1f}" for s, v in gaps.items()),
                             "epochs_own_vs_mse": " ".join(f"{s}:{a}/{b}" for s, (a, b) in epochs.items()),
                             "gap_pct_mean": float(np.mean(g)) if g else np.nan,
                             "gap_pct_max": float(np.max(g)) if g else np.nan})
    return pd.DataFrame(rows)


def test_table(R: Results) -> pd.DataFrame:
    rows = []
    for ds, h, loss, beta in specs.SELECTION_CHECK:
        for s in specs.SEEDS:
            row = {"dataset": ds, "horizon": h, "loss": loss, "beta": beta, "seed": s}
            for rule, tag in [("loss", "own"), (specs.SELECT_ON, "mse")]:
                row[f"test_mse_{tag}"] = R.mse(Run(ds, h, loss, beta, seed=s, select_on=rule))
                row[f"base_mse_{tag}"] = R.mse(Run(ds, h, specs.BASELINE, seed=s, select_on=rule))
                row[f"pct_vs_base_{tag}"] = pct(row[f"test_mse_{tag}"], row[f"base_mse_{tag}"])
            row["pct_own_vs_mse"] = pct(row["test_mse_own"], row["test_mse_mse"])
            # reconstruction check: epoch kept by the own-loss rerun vs the one read off the MSE run's log
            own = history(R, Run(ds, h, loss, beta, seed=s, select_on="loss"))
            msel = history(R, Run(ds, h, loss, beta, seed=s))
            k_own, _ = early_stop([e["val_loss"] for e in own], PATIENCE)
            k_rec, ok = early_stop([e["val_loss"] for e in msel], PATIENCE)
            row["epoch_own_rerun"], row["epoch_own_reconstructed"] = k_own + 1, (k_rec + 1) if ok else None
            # the gap as defined for gap_table (kept epoch vs best epoch of the validation-MSE run), taken from the
            # rerun so that it exists for every seed, including those the log cannot reconstruct
            m_msel = np.array([e["val_global_mse"] for e in msel])
            row["gap_pct_rerun"] = pct(own[k_own]["val_global_mse"], m_msel.min())
            rows.append(row)
    R.missing = []
    return pd.DataFrame(rows)


def summarize_test(t: pd.DataFrame) -> pd.DataFrame:
    out = []
    for (ds, h, loss, beta), g in t.groupby(["dataset", "horizon", "loss", "beta"], sort=False):
        r = {"dataset": ds, "horizon": h, "loss": loss, "beta": beta}
        for col in ["pct_vs_base_own", "pct_vs_base_mse", "pct_own_vs_mse"]:
            x = paired_test(g[col].values)
            r.update({f"{col}_mean": x["mean"], f"{col}_ci_lo": x["ci_lo"], f"{col}_ci_hi": x["ci_hi"],
                      f"{col}_p": x["p"], f"{col}_verdict": x["verdict"]})
        out.append(r)
    return pd.DataFrame(out)


def figure(R: Results, ds, h, loss, beta):
    plt = plot_style()
    from matplotlib.ticker import MaxNLocator
    seeds = specs.SEEDS
    # both rows as % change from epoch 1; top row on a +-1% scale (shared across seeds), bottom on +10..-20%,
    # with a dashed line through the kept epoch so its DBLoss minimum and its MSE are read at the same epoch
    fig, axes = plt.subplots(2, len(seeds), figsize=(3.0 * len(seeds), 5.2), sharex="col", sharey="row")
    for j, s in enumerate(seeds):
        hist = history(R, Run(ds, h, loss, beta, seed=s, select_on="loss"))
        if hist is None:
            print(f"  {ds} H{h} seed {s}: own-loss run missing")
            continue
        ep = np.arange(1, len(hist) + 1)
        k_loss, _ = early_stop([e["val_loss"] for e in hist], PATIENCE)
        m = np.array([e["val_global_mse"] for e in hist])
        k_mse = int(np.flatnonzero(m == m.min())[-1])
        for i, key in enumerate(["val_loss", "val_global_mse"]):
            ax = axes[i, j]
            raw = np.array([e[key] for e in hist])
            y = 100 * (raw / raw[0] - 1)
            ax.axhline(0, color="#bbbbbb", lw=0.8, zorder=0)
            ax.axvline(ep[k_loss], color=C_LOSS, lw=1.4, ls="--", zorder=2)
            ax.plot(ep, y, color="#7f7f7f", lw=1.5, zorder=1)
            ax.plot(ep[k_loss], y[k_loss], "o", ms=9, color=C_LOSS, mec="white", zorder=3,
                    label="epoch kept by early stopping")
            if i == 1:
                ax.plot(ep[k_mse], y[k_mse], "s", ms=8, mfc="none", mec=C_MSE, mew=2, zorder=4,
                        label="lowest validation MSE")
            if i == 0:
                ax.set_title(f"seed {s}")
        axes[1, j].set_xlabel("epoch")
        axes[1, j].xaxis.set_major_locator(MaxNLocator(integer=True))
    axes[0, 0].set_ylabel(f"validation {loss}, % change\n(scale ±1%)")
    axes[1, 0].set_ylabel("validation MSE, % change\n(scale +10% to −20%)")
    axes[0, 0].set_ylim(-1, 1)
    axes[1, 0].set_ylim(-20, 10)
    axes[1, 0].legend(fontsize="small", loc="lower left")
    fig.suptitle(f"{ds} H = {h}, {loss} β = {beta:g}, early-stopped on its own loss", y=1.0)
    fig.tight_layout()
    save_figure(fig, "result_selection_example",
          f"Both rows: % change from epoch 1. Circle and dashed line: epoch kept by early stopping on {loss} "
          f"(patience {PATIENCE}); square: epoch with the lowest validation MSE in the same run.")


PATIENCE = 10   # TFB's xPatch default, used by every run of the design


def main():
    R = Results()
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    g = gap_table(R)
    g.to_csv(TAB_DIR / "selection_gaps.csv", index=False)
    t = test_table(R)
    t.to_csv(TAB_DIR / "selection_test.csv", index=False)
    st = summarize_test(t)
    st.to_csv(TAB_DIR / "selection_test_summary.csv", index=False)
    checked = g.merge(pd.DataFrame(specs.SELECTION_CHECK, columns=["dataset", "horizon", "loss", "beta"]))
    worst = checked.sort_values("gap_pct_mean", ascending=False).iloc[0]   # rerun with own-loss selection
    figure(R, worst.dataset, int(worst.horizon), worst.loss, float(worst.beta))
    with pd.option_context("display.width", 220, "display.max_rows", 200):
        print(g.sort_values("gap_pct_mean", ascending=False).head(20).round(2).to_string(index=False))
        print(t[["dataset", "horizon", "loss", "seed", "epoch_own_rerun", "epoch_own_reconstructed", "gap_pct_rerun",
                 "pct_vs_base_own", "pct_vs_base_mse", "pct_own_vs_mse"]].round(2).to_string(index=False))
        print(st.round(3).to_string(index=False))


if __name__ == "__main__":
    main()

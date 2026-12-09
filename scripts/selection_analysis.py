"""Checkpoint selection on a model's own loss vs on validation MSE.

The value of DBLoss (and of AbsDBLoss and ArctanDBLoss) equals its seasonal term alone, because the
trend term is rescaled to it with a stop-gradient factor. Early stopping on that value ignores the
trend. The seeds run under both rules (SEEDS_BOTH, the ones run before the switch) give:

  * gap: how much higher validation MSE is at the epoch kept by the loss itself than at the epoch with
    the lowest validation MSE, per run (from the per-epoch validation log of the own-loss run);
  * the change in test MSE vs ArctanLoss under each rule, the baseline selected by the same rule.

Outputs:
  results/tables/selection_rules.csv            every configuration and setting
  figures/result_selection_exchange_h96.{png,pdf}  validation DBLoss and MSE per epoch (EXAMPLE)

    python scripts/selection_analysis.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from results_lib import PROJECT_ROOT, Results, pct  # noqa: E402
from experiments import specs  # noqa: E402
from experiments.specs import Run  # noqa: E402
from window_analysis import _style, _save  # noqa: E402

TAB_DIR = PROJECT_ROOT / "results" / "tables"
SEEDS_BOTH = [2021, 2022, 2023]       # run under both selection rules
RULES = {"loss": "own loss", specs.SELECT_ON: "validation MSE"}
EXAMPLE = ("Exchange", 96, "DBLoss", 0.8)
C_LOSS, C_MSE = "#f47230", "#257de0"   # checked for CVD separation


def history(R: Results, run: Run):
    """Per-epoch validation log of a run, or None."""
    r = R.find(run, need_predictions=False)
    if r is None:
        return None
    diags = sorted((PROJECT_ROOT / r.path).parent.joinpath("diagnostics").glob("*.json"))
    return json.loads(diags[0].read_text()) if diags else None


def kept(hist, key):
    """Index of the epoch EarlyStopping keeps on `key` (last minimum: ties count as improvements)."""
    v = [e[key] for e in hist]
    return max(i for i, x in enumerate(v) if x == min(v))


def configurations():
    """(loss, beta) of every configuration of the design."""
    out = [(specs.BASELINE, None)]
    out += [(d, b) for d in specs.DECOMPOSED_LOSSES for b in specs.BETAS]
    out += sorted({(specs.CONTROL_DECOMP, r.beta) for r in specs.control_runs()})
    return out


def table(R: Results) -> pd.DataFrame:
    rows = []
    for ds in specs.DATASETS:
        for h in specs.HORIZONS:
            for loss, beta in configurations():
                gaps, change = [], {k: [] for k in RULES}
                for s in SEEDS_BOTH:
                    hist = history(R, Run(ds, h, loss, beta, seed=s, select_on="loss"))
                    if hist is not None:
                        m = np.array([e["val_global_mse"] for e in hist])
                        gaps.append(pct(m[kept(hist, "val_loss")], m.min()))
                    for rule in RULES:
                        b = R.mse(Run(ds, h, specs.BASELINE, seed=s, select_on=rule))
                        v = R.mse(Run(ds, h, loss, beta, seed=s, select_on=rule))
                        change[rule].append(pct(v, b))
                R.missing = []
                if len(gaps) < len(SEEDS_BOTH):
                    continue
                rows.append({"dataset": ds, "horizon": h, "loss": loss, "beta": beta,
                             "gap_pct_per_seed": " ".join(f"{g:.1f}" for g in gaps),
                             "gap_pct_mean": float(np.mean(gaps)), "gap_pct_max": float(np.max(gaps)),
                             "pct_mse_own_loss": float(np.mean(change["loss"])),
                             "pct_mse_val_mse": float(np.mean(change[specs.SELECT_ON]))})
    return pd.DataFrame(rows)


def figure(R: Results):
    ds, h, loss, beta = EXAMPLE
    plt = _style()
    fig, axes = plt.subplots(2, len(SEEDS_BOTH), figsize=(3.6 * len(SEEDS_BOTH), 5.2), sharex="col")
    for j, s in enumerate(SEEDS_BOTH):
        hist = history(R, Run(ds, h, loss, beta, seed=s, select_on="loss"))
        if hist is None:
            print(f"  {ds} H{h} seed {s}: validation log missing")
            continue
        ep = np.arange(1, len(hist) + 1)
        k_loss, k_mse = kept(hist, "val_loss"), kept(hist, "val_global_mse")
        for i, (key, name) in enumerate([("val_loss", f"validation {loss}"), ("val_global_mse", "validation MSE")]):
            ax = axes[i, j]
            y = np.array([e[key] for e in hist])
            ax.plot(ep, y, color="#7f7f7f", lw=1.5, zorder=1)
            ax.plot(ep[k_loss], y[k_loss], "o", ms=9, color=C_LOSS, mec="white", zorder=3,
                    label=f"kept by {loss}")
            ax.plot(ep[k_mse], y[k_mse], "s", ms=8, mfc="none", mec=C_MSE, mew=2, zorder=4,
                    label="kept by validation MSE")
            if j == 0:
                ax.set_ylabel(name)
            if i == 0:
                ax.set_title(f"seed {s}")
        axes[1, j].set_xlabel("epoch")
    axes[0, 0].legend(fontsize="small", loc="upper right")
    fig.suptitle(f"{ds} H = {h}, {loss} β = {beta:g}: what each selection rule keeps", y=1.0)
    fig.tight_layout()
    _save(fig, "result_selection_exchange_h96",
          f"Run early-stopped on its own loss (patience 10). Circle: epoch kept by {loss}; square: epoch with the "
          f"lowest validation MSE.")
    plt.close(fig)


def main():
    R = Results()
    t = table(R)
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    t.to_csv(TAB_DIR / "selection_rules.csv", index=False)
    figure(R)
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(t.sort_values("gap_pct_mean", ascending=False).round(2).to_string(index=False))


if __name__ == "__main__":
    main()

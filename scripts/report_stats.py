#!/usr/bin/env python3
"""Statistics quoted in the text of the report, computed from the result tables in results/tables/.

    python scripts/report_stats.py

Needs only the tables written by scripts/assess_losses.py (which are in the repository), so it runs
without the trained models.

Outputs (labels of report/report.tex in brackets)
  results/tables/holm_main.csv            the 32 comparisons of the main table, with Holm's correction  [tab:main]
  results/tables/holm_control.csv         the 20 comparisons of the control table, with Holm's correction  [tab:control]
  results/tables/arctan_vs_dbloss.csv     ArctanDBLoss vs DBLoss at equal beta, 24 configurations  [sec:discussion]
  results/tables/selected_vs_default.csv  beta chosen on validation vs beta = 0.5, per setting and loss  [sec:beta]
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from results_lib import ALPHA_TEST, TAB_DIR, paired_test, pct  # noqa: E402


def holm(p, alpha: float = ALPHA_TEST) -> np.ndarray:
    """Holm's step-down procedure: True where the hypothesis is rejected at family-wise level alpha."""
    p = np.asarray(p, dtype=float)
    reject = np.zeros(len(p), dtype=bool)
    for k, i in enumerate(np.argsort(p)):
        if p[i] > alpha / (len(p) - k):
            break
        reject[i] = True
    return reject


def holm_main() -> pd.DataFrame:
    """Every MSE comparison of the main table: 8 settings x {DBLoss, ArctanDBLoss} x {beta = 0.5, selected beta}."""
    s = pd.read_csv(TAB_DIR / "assessment_summary.csv")
    rows = []
    for r in s.itertuples():
        for which, label in (("fixed", "beta=0.5"), ("selected", "selected beta")):
            rows.append({"dataset": r.dataset, "horizon": r.horizon, "loss": r.comparison.split(" vs ")[0],
                         "beta": label, "pct_mse_mean": getattr(r, f"{which}_pct_mse_mean"),
                         "p": getattr(r, f"{which}_pct_mse_p")})
    out = pd.DataFrame(rows)
    out["significant"] = out.p < ALPHA_TEST
    out["significant_holm"] = holm(out.p)
    return out


def holm_control() -> pd.DataFrame:
    """The MSE comparisons of the control table: AbsDBLoss vs ArctanLoss and DBLoss vs AbsDBLoss."""
    c = pd.read_csv(TAB_DIR / "control_absdbloss.csv")
    out = c[(c.metric == "mse") & c.comparison.str.contains("AbsDBLoss")][
        ["dataset", "horizon", "beta", "comparison", "pct_mean", "p"]].reset_index(drop=True)
    out["significant"] = out.p < ALPHA_TEST
    out["significant_holm"] = holm(out.p)
    return out


def arctan_vs_dbloss() -> pd.DataFrame:
    """% change in test MSE of ArctanDBLoss vs DBLoss at the same beta and seed."""
    b = pd.read_csv(TAB_DIR / "beta_selection.csv")
    p = b.pivot_table(index=["dataset", "horizon", "beta", "seed"], columns="loss", values="test_mse").reset_index()
    p["pct"] = pct(p.ArctanDBLoss, p.DBLoss)
    rows = []
    for (ds, h, beta), g in p.groupby(["dataset", "horizon", "beta"]):
        t = paired_test(g.pct.values)
        rows.append({"dataset": ds, "horizon": h, "beta": beta, "pct_mse_mean": t["mean"],
                     "ci_lo": t["ci_lo"], "ci_hi": t["ci_hi"], "p": t["p"], "verdict": t["verdict"]})
    return pd.DataFrame(rows)


def selected_vs_default() -> pd.DataFrame:
    """% change in test MSE of the validation-selected beta vs beta = 0.5, same loss and seed."""
    s = pd.read_csv(TAB_DIR / "assessment_per_seed.csv")
    s["pct"] = pct(s.selected_mse, s.fixed_mse)
    rows = []
    for (ds, h, loss), g in s.groupby(["dataset", "horizon", "decomposed"], sort=False):
        t = paired_test(g.pct.values)
        rows.append({"dataset": ds, "horizon": h, "loss": loss,
                     "selected_betas": " ".join(f"{b:g}" for b in g.selected_beta),
                     "n_seeds": len(g), "val_picked_test_best": int((g.selected_beta == g.test_best_beta).sum()),
                     "pct_mse_mean": t["mean"], "ci_lo": t["ci_lo"], "ci_hi": t["ci_hi"], "p": t["p"],
                     "verdict": t["verdict"]})
    return pd.DataFrame(rows)


def main():
    main_, ctl, arc, sel = holm_main(), holm_control(), arctan_vs_dbloss(), selected_vs_default()
    main_.to_csv(TAB_DIR / "holm_main.csv", index=False)
    ctl.to_csv(TAB_DIR / "holm_control.csv", index=False)
    arc.to_csv(TAB_DIR / "arctan_vs_dbloss.csv", index=False)
    sel.to_csv(TAB_DIR / "selected_vs_default.csv", index=False)

    pd.set_option("display.width", 200)
    print(f"Main table: {main_.significant.sum()} of {len(main_)} comparisons significant at p < {ALPHA_TEST}, "
          f"{main_.significant_holm.sum()} after Holm's correction:")
    print(main_[main_.significant_holm].round(4).to_string(index=False))
    print(f"\nControl table: {ctl.significant.sum()} of {len(ctl)} significant, "
          f"{ctl.significant_holm.sum()} after Holm's correction:")
    print(ctl[ctl.significant_holm].round(4).to_string(index=False))
    big = arc[arc.pct_mse_mean.abs() > 0.6]
    sig = arc[arc.p < ALPHA_TEST]
    print(f"\nArctanDBLoss vs DBLoss at equal beta: {len(arc) - len(big)} of {len(arc)} within 0.6%; "
          f"{len(sig)} significant ({int((sig.pct_mse_mean < 0).sum())} in favour of ArctanDBLoss). Beyond 0.6%:")
    print(big.round(4).to_string(index=False))
    db = sel[sel.loss == "DBLoss"]
    print(f"\nSelected beta vs beta = 0.5: validation picks the test-best beta for DBLoss in "
          f"{db.val_picked_test_best.sum()} of {db.n_seeds.sum()} cases. Significant differences:")
    print(sel[sel.p < ALPHA_TEST].round(4).to_string(index=False))


if __name__ == "__main__":
    main()

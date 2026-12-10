#!/usr/bin/env python3
"""Supplementary study: sensitivity of DBLoss to the loss smoothing factor (report appendix
"Supplementary Sensitivity Analysis", label app:alpha_sensitivity).

Earlier configuration, not the main TFB one: model alpha 0.08, DBLoss with beta = 0.5 and the loss's own
alpha in {0.04, 0.08, 0.16, 0.32}, ETTh1 and ETTh2 at H = 96 and 720, seeds 2021-2025, early stopping and
checkpoint selection on validation MSE: 80 runs, listed in tasks.jsonl (one run per line).

    python experiments/alpha_sensitivity/alpha_sensitivity.py run --gpus 0 1   # 1. train the 80 runs
    python scripts/index_results.py                                            # 2. index them
    python experiments/alpha_sensitivity/alpha_sensitivity.py collect          # 3. -> results.csv
    python experiments/alpha_sensitivity/alpha_sensitivity.py analyse          # 4. -> tables, figures

`analyse` needs only results.csv, which is in the repository, so step 4 runs without training.

Outputs
  experiments/alpha_sensitivity/results.csv           one row per run: validation and test metrics
  experiments/alpha_sensitivity/summary.csv           mean, sd and count per setting and loss alpha
  experiments/alpha_sensitivity/permutation_tests.csv loss alpha 0.32 vs 0.08: exact paired permutation tests
  figures/alpha_{test_mse,test_mae,val_mse}.{pdf,png}  the appendix figures
"""

import argparse
import json
import sys
import time
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
TASKS = HERE / "tasks.jsonl"
RESULTS = HERE / "results.csv"
INDEX = PROJECT_ROOT / "results" / "index.csv"
FIG_DIR = PROJECT_ROOT / "figures"
REFERENCE, CANDIDATE = 0.08, 0.32          # the model's alpha, and the value compared with it
LOSS_ALPHAS = [0.04, 0.08, 0.16, 0.32]


def run(gpus):
    """Train every task not done yet (experiments/run_one.py skips finished ones), one per GPU."""
    from experiments.run_experiments import LOG_ROOT, run_local
    n = sum(1 for line in TASKS.read_text().splitlines() if line.strip())
    log_dir = LOG_ROOT / f"alpha_{time.strftime('%Y%m%d_%H%M%S')}"
    log_dir.mkdir(parents=True, exist_ok=True)
    failed = run_local(TASKS, n, gpus, log_dir)
    print(f"Finished: {n - failed} succeeded, {failed} failed. Next: python scripts/index_results.py && "
          f"python {Path(__file__).relative_to(PROJECT_ROOT)} collect")
    sys.exit(1 if failed else 0)


def collect():
    """Write results.csv from results/index.csv: the indexed run of every task (the latest if repeated)."""
    idx = pd.read_csv(INDEX)
    rows = []
    for line in TASKS.read_text().splitlines():
        if not line.strip():
            continue
        t = json.loads(line)
        hp = dict(t["hp"])
        hp_json = json.dumps(hp, sort_keys=True)
        m = idx[(idx.hp_json == hp_json) & (idx.seed == t["seed"])]
        if m.empty:
            print(f"  missing: {hp['dataset']} H{hp['horizon']} loss alpha {hp['loss_alpha']} seed {t['seed']}")
            continue
        r = m.sort_values("created_utc").iloc[-1]
        rows.append({"dataset": hp["dataset"], "horizon": hp["horizon"], "loss_alpha": hp["loss_alpha"],
                     "seed": t["seed"], "best_epoch": r.ckpt_epoch, "total_epochs": r.n_epochs,
                     "val_mse": r.val_mse_ckpt, "val_mae": r.val_mae_ckpt,
                     "test_mse": r.mse_norm, "test_mae": r.mae_norm})
    out = pd.DataFrame(rows).sort_values(["dataset", "horizon", "loss_alpha", "seed"], ascending=[True, False, True, True])
    out.to_csv(RESULTS, index=False)
    print(f"wrote {len(out)} runs to {RESULTS.relative_to(PROJECT_ROOT)}")


def permutation_test(differences: np.ndarray) -> float:
    """Exact two-sided paired permutation (sign-flip) test of a zero mean difference."""
    observed = abs(differences.mean())
    flipped = [abs((differences * np.array(signs)).mean())
               for signs in product([-1, 1], repeat=len(differences))]
    return float(np.mean(np.array(flipped) >= observed - 1e-12))


def figures(df: pd.DataFrame):
    """Mean +/- sd over seeds of each metric against the loss alpha, one panel per setting."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for metric in ["test_mse", "test_mae", "val_mse"]:
        fig, axes = plt.subplots(2, 2, figsize=(9, 6))
        for ax, ((dataset, horizon), group) in zip(axes.flat, df.groupby(["dataset", "horizon"])):
            stats = group.groupby("loss_alpha")[metric].agg(["mean", "std"])
            ax.errorbar(stats.index, stats["mean"], yerr=stats["std"], marker="o", linewidth=1.6, capsize=4)
            ax.axvline(REFERENCE, linestyle="--", color="gray", alpha=0.6)
            ax.set_title(f"{dataset}, H={horizon}")
            ax.set_xlabel("Loss alpha")
            ax.set_ylabel(metric.replace("_", " ").upper())
            ax.set_xticks(LOSS_ALPHAS)
            ax.grid(alpha=0.2)
        fig.tight_layout()
        for ext, kw in (("pdf", {}), ("png", {"dpi": 300})):
            fig.savefig(FIG_DIR / f"alpha_{metric}.{ext}", bbox_inches="tight", **kw)
        plt.close(fig)


def analyse():
    """Summary, permutation tests, figures and the numbers quoted in the appendix."""
    df = pd.read_csv(RESULTS)
    df.groupby(["dataset", "horizon", "loss_alpha"])[["val_mse", "val_mae", "test_mse", "test_mae"]] \
      .agg(["mean", "std", "count"]).to_csv(HERE / "summary.csv")

    tests, numbers = [], []
    for (dataset, horizon), g in df.groupby(["dataset", "horizon"]):
        for metric in ["test_mse", "test_mae"]:
            paired = g.pivot(index="seed", columns="loss_alpha", values=metric)
            assert len(paired) == 5 and not paired.isna().any().any(), f"{dataset} H{horizon}: incomplete"
            base, cand = paired[REFERENCE].to_numpy(), paired[CANDIDATE].to_numpy()
            diff = base - cand
            tests.append({"dataset": dataset, "horizon": horizon, "metric": metric,
                          "baseline_mean": base.mean(), "candidate_mean": cand.mean(),
                          "baseline_std": base.std(ddof=1), "candidate_std": cand.std(ddof=1),
                          "improvement_pct": 100 * (base.mean() - cand.mean()) / base.mean(),
                          "wins": int((diff > 0).sum()), "seeds": len(diff), "p_value": permutation_test(diff)})
        means = g.groupby("loss_alpha")[["val_mse", "test_mse", "test_mae"]].mean()
        picked = means.val_mse.idxmin()
        numbers.append({"dataset": dataset, "horizon": horizon,
                        "best_test_mse": means.test_mse.idxmin(), "best_test_mae": means.test_mae.idxmin(),
                        "picked_on_validation": picked,
                        "picked_mse_reduction_pct": 100 * (1 - means.test_mse[picked] / means.test_mse[REFERENCE]),
                        "picked_mae_reduction_pct": 100 * (1 - means.test_mae[picked] / means.test_mae[REFERENCE])})
    tests = pd.DataFrame(tests)
    tests.to_csv(HERE / "permutation_tests.csv", index=False)
    figures(df)

    numbers = pd.DataFrame(numbers)
    mse, mae = tests[tests.metric == "test_mse"], tests[tests.metric == "test_mae"]
    pd.set_option("display.width", 200)
    print(numbers.round(3).to_string(index=False))
    print(f"\nloss alpha {CANDIDATE} vs {REFERENCE}:")
    print(f"  lowest mean test MSE in {(numbers.best_test_mse == CANDIDATE).sum()} of {len(numbers)} settings, "
          f"lowest MAE in {(numbers.best_test_mae == CANDIDATE).sum()}")
    print(f"  mean reduction: {mse.improvement_pct.mean():.2f}% MSE, {mae.improvement_pct.mean():.2f}% MAE")
    print(f"  sd of test MSE lower in {(mse.candidate_std < mse.baseline_std).sum()} of {len(mse)} settings")
    print(f"  seeds better: {mse.wins.sum()} of {mse.seeds.sum()} (MSE), {mae.wins.sum()} of {mae.seeds.sum()} (MAE)")
    print(f"  significant permutation tests (p < 0.05): {(tests.p_value < 0.05).sum()} of {len(tests)}; "
          f"smallest p {tests.p_value.min():.4f}")
    print(f"Selection on mean validation MSE picks {CANDIDATE} in {(numbers.picked_on_validation == CANDIDATE).sum()} "
          f"of {len(numbers)} settings; mean test reduction vs {REFERENCE}: "
          f"{numbers.picked_mse_reduction_pct.mean():.2f}% MSE, {numbers.picked_mae_reduction_pct.mean():.2f}% MAE")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("run", help="train the runs of tasks.jsonl").add_argument(
        "--gpus", nargs="+", default=["0"], help="GPU ids to use, one run per GPU")
    sub.add_parser("collect", help="results/index.csv -> results.csv")
    sub.add_parser("analyse", help="results.csv -> tables and figures")
    args = ap.parse_args()
    if args.cmd == "run":
        run(args.gpus)
    elif args.cmd == "collect":
        collect()
    else:
        analyse()


if __name__ == "__main__":
    main()

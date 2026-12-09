from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("alpha_full_results.csv")

out = Path("alpha_figures")
out.mkdir(exist_ok=True)

summary = df.groupby(
    ["dataset", "horizon", "loss_alpha"]
)[["val_mse", "val_mae", "test_mse", "test_mae"]].agg(
    ["mean", "std", "count"]
)

summary.to_csv("alpha_summary.csv")

for metric in ["test_mse", "test_mae", "val_mse"]:

    fig, axes = plt.subplots(2, 2, figsize=(9, 6))

    for ax, ((dataset, horizon), group) in zip(
        axes.flat, df.groupby(["dataset", "horizon"])
    ):
        stats = group.groupby("loss_alpha")[metric].agg(
            ["mean", "std"]
        )

        ax.errorbar(
            stats.index,
            stats["mean"],
            yerr=stats["std"],
            marker="o",
            linewidth=1.6,
            capsize=4
        )

        ax.axvline(
            0.08, linestyle="--",
            color="gray", alpha=0.6
        )

        ax.set_title(f"{dataset}, H={horizon}")
        ax.set_xlabel("Loss alpha")
        ax.set_ylabel(metric.replace("_", " ").upper())
        ax.set_xticks([0.04, 0.08, 0.16, 0.32])
        ax.grid(alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        out / f"alpha_{metric}.pdf",
        bbox_inches="tight"
    )

    fig.savefig(
        out / f"alpha_{metric}.png",
        dpi=300, bbox_inches="tight"
    )

    plt.close(fig)

print("SUCCESS: All figures generated")
print("Saved: alpha_summary.csv")

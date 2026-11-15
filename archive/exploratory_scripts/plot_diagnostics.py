#!/usr/bin/env python3
import json
import os
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def load_diag(file_path):
    with open(file_path, "r") as f:
        return json.load(f)

def main():
    diag_dir = Path("diagnostics")
    if not diag_dir.exists():
        print(f"Directory {diag_dir} does not exist.")
        return

    filter_prefix = sys.argv[1] if len(sys.argv) > 1 else ""

    # Find matching json files
    if filter_prefix:
        all_files = sorted(diag_dir.glob(f"*{filter_prefix}*.json"))
    else:
        all_files = sorted(diag_dir.glob("*.json"))

    if not all_files:
        print(f"No diagnostic files found matching '{filter_prefix}'.")
        return

    color_cycle = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9"]
    markers = ["o", "s", "^", "v", "D", "P"]

    # Load all runs
    runs = {}
    for f in all_files:
        label = f.stem.replace("_h96", "")
        runs[label] = load_diag(f)

    print(f"Plotting {len(runs)} runs: {list(runs.keys())}")

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    title_suffix = f" ({filter_prefix})" if filter_prefix else ""
    fig.suptitle(f"Epoch-by-Epoch Diagnostic{title_suffix}", fontsize=16, fontweight="bold")

    metrics_to_plot = [
        ("val_global_arctan", "Val Global Arctan Loss", axes[0, 0]),
        ("val_global_mse", "Val Global MSE", axes[0, 1]),
        ("val_global_mae", "Val Global MAE", axes[0, 2]),
        ("val_trend_arctan", "Val Trend Arctan Loss", axes[1, 0]),
        ("val_season_arctan", "Val Season Arctan Loss", axes[1, 1]),
        ("train_loss", "Training Loss", axes[1, 2]),
    ]

    for key, title, ax in metrics_to_plot:
        for idx, (label, data) in enumerate(runs.items()):
            epochs = [d["epoch"] for d in data]
            vals = [d.get(key, None) for d in data]
            color = color_cycle[idx % len(color_cycle)]
            marker = markers[idx % len(markers)]
            ax.plot(epochs, vals, marker=marker, label=label, color=color, linewidth=2, markersize=5)

        ax.set_title(title, fontsize=13, fontweight="bold")
        ax.set_xlabel("Epoch", fontsize=11)
        ax.grid(True, linestyle="--", alpha=0.6)
        ax.legend(fontsize=9)

    plt.tight_layout()
    out_dir = Path("figures")
    out_dir.mkdir(exist_ok=True)
    out_name = f"{filter_prefix}_diagnostic.png" if filter_prefix else "arctan_vs_decomp_diagnostic.png"
    out_path = out_dir / out_name
    plt.savefig(out_path, dpi=200)
    print(f"\n[Saved figure to {out_path}]")

if __name__ == "__main__":
    main()

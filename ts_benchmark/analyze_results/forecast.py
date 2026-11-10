"""Lookback + ground truth + predictions of every loss, for hand-picked windows and channels."""
from __future__ import annotations

import warnings

import matplotlib.pyplot as plt
import numpy as np

from . import config
from .load import discover_runs, find_run, load_dataset, load_slices, locate_test_start
from .style import apply_style, save


def make_forecast_figures(dataset: str, horizon: int, windows: list[int], channels: list[int],
                          lookback_show: int | None = None) -> None:
    apply_style()
    runs = discover_runs()

    data, used = {}, []
    for loss in config.LOSSES:
        run = find_run(runs, loss, dataset, horizon)
        if run is None:
            warnings.warn(f"No run for {loss} / {dataset} / H={horizon}; skipping it.")
            continue
        data[loss] = load_slices(run, windows, channels)
        used.append(run)
    if not data:
        raise SystemExit(f"No runs at all for {dataset} H={horizon}.")

    ref_loss = next(iter(data))
    ref = data[ref_loss]
    for loss, d in data.items():
        if not np.allclose(d["actual"], ref["actual"], equal_nan=True):
            warnings.warn(f"Ground truth of {loss} differs from {ref_loss}; runs are not comparable.")
    seq_lens = {r.seq_len for r in used}
    if len(seq_lens) != 1 or None in seq_lens:
        raise SystemExit(f"Runs use different (or unknown) seq_len values {seq_lens}; cannot build lookback.")
    seq_len = seq_lens.pop()

    frame = load_dataset(dataset)
    values = frame.to_numpy(dtype=float)
    start = locate_test_start(values, ref["first"], ref["last"], ref["n"])
    print(f"{dataset}: test targets start at row {start}; {ref['n']} windows; seq_len={seq_len}")

    x_fore = np.arange(horizon)
    for wi, w in enumerate(windows):
        lo = start + w - seq_len
        if lo < 0:
            raise ValueError(f"Window {w} needs rows before the start of the dataset.")
        for ci, ch in enumerate(channels):
            look = values[lo:start + w, ch]
            if lookback_show:
                look = look[-lookback_show:]
            x_back = np.arange(-len(look), 0)

            fig, ax = plt.subplots(figsize=(9, 3.6))
            ax.plot(x_back, look, color=config.LOOKBACK_COLOR, lw=1.2, label="Lookback")
            ax.plot(x_fore, ref["actual"][wi, :, ci], color=config.TRUTH_COLOR, lw=1.8, label="Ground truth")
            for loss, d in data.items():
                ax.plot(x_fore, d["pred"][wi, :, ci], color=config.COLORS[loss], lw=1.3,
                        label=config.LABELS[loss])
            ax.axvline(0, ls="--", lw=0.8, color=config.LOOKBACK_COLOR)
            ax.set_xlabel("Time step relative to forecast start")
            ax.set_ylabel("Value (original scale)")
            name = frame.columns[ch]
            ax.set_title(f"{dataset} · horizon {horizon} · window {w} · channel {name}")
            ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.22))
            save(fig, f"forecast_{dataset}_h{horizon}_w{w}_c{ch}")

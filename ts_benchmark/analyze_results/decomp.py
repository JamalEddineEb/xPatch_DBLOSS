"""Signal vs trend vs seasonal, using the project's own DECOMP class."""
from __future__ import annotations

import importlib
import warnings

import matplotlib.pyplot as plt
import numpy as np
import torch

from . import config
from .load import load_dataset
from .style import apply_style, save


def _get_decomp(module_path: str):
    try:
        return importlib.import_module(module_path).DECOMP
    except (ImportError, AttributeError) as e:
        raise SystemExit(
            f"Could not import DECOMP from '{module_path}' ({e}). Run from the TFB repo root with the "
            "TFB environment active, or pass --decomp-module <module that defines DECOMP>."
        )


def plot_decomposition(dataset: str, channel: int, start: int, length: int, alphas: list[float],
                       module_path: str, train_fraction: float = 0.6) -> None:
    """The channel is standardized with its first `train_fraction` of the series (as training does),
    then `length` points from `start` are decomposed. Use length = horizon to see what DBLoss sees."""
    apply_style()
    DECOMP = _get_decomp(module_path)

    frame = load_dataset(dataset)
    series = frame.iloc[:, channel].to_numpy(dtype=float)
    ref = series[: int(len(series) * train_fraction)]
    series = (series - ref.mean()) / ref.std()
    x = series[start:start + length]
    if len(x) < length:
        raise ValueError(f"Series has only {len(x)} points after row {start}; need {length}.")
    # DECOMP builds its EMA weights on the GPU, so input and module must live on the same device.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    inp = torch.tensor(x, dtype=torch.float32, device=device).view(1, -1, 1)

    fig, axes = plt.subplots(2, len(alphas), figsize=(4.6 * len(alphas), 5.0), sharex=True,
                             sharey="row", squeeze=False)
    t = np.arange(length)
    for col, alpha in enumerate(alphas):
        module = DECOMP(alpha)
        if hasattr(module, "to"):
            module = module.to(device)
        if hasattr(module, "eval"):
            module.eval()
        with torch.no_grad():
            season, trend = module(inp)          # same call and order as in DBLoss
        season = season.squeeze().cpu().numpy()
        trend = trend.squeeze().cpu().numpy()
        if not np.allclose(season + trend, x, atol=1e-4):
            warnings.warn(f"alpha={alpha}: seasonal + trend does not reconstruct the signal.")

        top, bottom = axes[0, col], axes[1, col]
        top.plot(t, x, color=config.TRUTH_COLOR, lw=1.2, label="Signal")
        top.plot(t, trend, color=config.COLORS["Arctan"], lw=2.0, label="Trend (EMA)")
        top.set_title(f"alpha = {alpha}")
        bottom.plot(t, season, color=config.COLORS["DBLoss"], lw=1.2, label="Seasonal (signal - trend)")
        bottom.axhline(0, color=config.LOOKBACK_COLOR, lw=0.8)
        bottom.set_xlabel("Time step")
        if col == 0:
            top.set_ylabel("Standardized value")
            bottom.set_ylabel("Standardized value")
            top.legend(loc="best")
            bottom.legend(loc="best")
    fig.suptitle(f"{dataset} · channel {frame.columns[channel]} · rows {start}–{start + length - 1}")
    fig.tight_layout()
    save(fig, f"decomp_{dataset}_c{channel}_s{start}_L{length}")
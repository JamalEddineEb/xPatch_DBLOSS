"""Shared matplotlib style and figure saving."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from . import config


def apply_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 120,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "legend.frameon": False,
        "pdf.fonttype": 42,   # editable text in PDF
    })


def save(fig, name: str) -> None:
    config.OUT_DIR.mkdir(parents=True, exist_ok=True)
    for ext in config.FORMATS:
        path = config.OUT_DIR / f"{name}.{ext}"
        fig.savefig(path)
        print(f"saved {path}")
    plt.close(fig)

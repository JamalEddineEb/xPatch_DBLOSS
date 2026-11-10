"""Reading TFB results: run discovery, metrics, saved true/pred arrays, dataset alignment."""
from __future__ import annotations

import base64
import pickle
import json
import re
import tarfile
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from . import config

# test_report.<timestamp>.<host...>.<pid>.csv  /  xPatch.<timestamp>.<host...>.<pid>.csv.tar.gz
# The pid is shared by the two files of one run, so it is used to pair them.
_REPORT_RE = re.compile(r"^test_report\.(?P<ts>\d+)\..*\.(?P<pid>\d+)\.csv$")
_ARCHIVE_RE = re.compile(r"^.*\.(?P<pid>\d+)\.csv\.tar\.gz$")


@dataclass
class Run:
    loss: str
    dataset: str
    horizon: int
    seq_len: Optional[int]
    timestamp: int
    report: Path
    archive: Optional[Path]
    metrics: dict


# --------------------------------------------------------------------------- runs
def _read_report(path: Path):
    """Return (horizon, hyper-params, metrics) from one test_report CSV."""
    df = pd.read_csv(path)
    value_cols = [c for c in df.columns if c not in ("strategy_args", "metric_name")]
    if len(value_cols) != 1:
        raise ValueError(f"{path}: expected one value column, found {value_cols}")
    col = value_cols[0]
    hyper_params = json.loads(col.split(";", 1)[1])
    horizon = int(json.loads(df["strategy_args"].iloc[0])["horizon"])
    metrics = dict(zip(df["metric_name"], df[col].astype(float)))
    return horizon, hyper_params, metrics


def discover_runs(results_dir=None, losses=None) -> list[Run]:
    """Find every run under <results_dir>/<loss>/<dataset>/. Keeps the latest run per setting."""
    results_dir = Path(results_dir) if results_dir else config.RESULTS_DIR
    losses = list(losses) if losses else config.LOSSES
    latest: dict[tuple, Run] = {}

    for loss in losses:
        loss_dir = results_dir / loss
        if not loss_dir.is_dir():
            warnings.warn(f"No folder for loss '{loss}' at {loss_dir}")
            continue
        for ds_dir in sorted(p for p in loss_dir.iterdir() if p.is_dir()):
            archives = {}
            for a in ds_dir.glob("*.csv.tar.gz"):
                m = _ARCHIVE_RE.match(a.name)
                if m:
                    archives[m["pid"]] = a
            for rep in sorted(ds_dir.glob("test_report.*.csv")):
                m = _REPORT_RE.match(rep.name)
                if m is None:
                    continue
                horizon, hp, metrics = _read_report(rep)
                logged = hp.get("loss")
                if logged is not None and logged != loss:
                    raise ValueError(
                        f"{rep} is in folder '{loss}' but was trained with loss '{logged}'."
                    )
                run = Run(
                    loss=loss,
                    dataset=ds_dir.name,
                    horizon=horizon,
                    seq_len=int(hp["seq_len"]) if "seq_len" in hp else None,
                    timestamp=int(m["ts"]),
                    report=rep,
                    archive=archives.get(m["pid"]),
                    metrics=metrics,
                )
                key = (loss, run.dataset, horizon)
                prev = latest.get(key)
                if prev is not None:
                    warnings.warn(f"Duplicate runs for {key}; keeping the most recent.")
                if prev is None or run.timestamp > prev.timestamp:
                    latest[key] = run
    return sorted(latest.values(), key=lambda r: (r.loss, r.dataset, r.horizon))


def metrics_frame(runs: list[Run]) -> pd.DataFrame:
    rows = [
        {"loss": r.loss, "dataset": r.dataset, "horizon": r.horizon, "seq_len": r.seq_len, **r.metrics}
        for r in runs
    ]
    return pd.DataFrame(rows)


def find_run(runs: list[Run], loss: str, dataset: str, horizon: int) -> Optional[Run]:
    for r in runs:
        if (r.loss, r.dataset, r.horizon) == (loss, dataset, horizon):
            return r
    return None


# ------------------------------------------------------------------------ arrays
def _decode(cell: str) -> np.ndarray:
    # TFB stores arrays as base64-encoded pickles inside the result CSV (your own files).
    return np.asarray(pickle.loads(base64.b64decode(cell)))


def _canonical(arr: np.ndarray, horizon: int) -> np.ndarray:
    if arr.ndim == 4 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 3 or arr.shape[1] != horizon:
        raise ValueError(f"Unexpected array shape {arr.shape}; expected [windows, {horizon}, channels]")
    return arr


def load_arrays(run: Run) -> tuple[np.ndarray, np.ndarray]:
    """Return (actual, predicted), each [windows, horizon, channels]."""
    if run.archive is None:
        raise FileNotFoundError(f"No .tar.gz archive found for {run.report.name}")
    with tarfile.open(run.archive, "r:gz") as tar:
        members = [m for m in tar.getmembers() if m.isfile() and m.name.endswith(".csv")]
        if len(members) != 1:
            raise ValueError(f"{run.archive}: expected one CSV, found {[m.name for m in members]}")
        df = pd.read_csv(tar.extractfile(members[0]), usecols=["actual_data", "inference_data"])
    actual = _canonical(_decode(df["actual_data"].iloc[0]), run.horizon)
    pred = _canonical(_decode(df["inference_data"].iloc[0]), run.horizon)
    if actual.shape != pred.shape:
        raise ValueError(f"actual {actual.shape} and prediction {pred.shape} differ in shape")
    return actual, pred


def load_slices(run: Run, windows: list[int], channels: list[int]) -> dict:
    """Load a run and keep only the requested windows/channels (frees the large arrays)."""
    actual, pred = load_arrays(run)
    n, h, c = actual.shape
    bad_w = [w for w in windows if not 0 <= w < n]
    bad_c = [ch for ch in channels if not 0 <= ch < c]
    if bad_w or bad_c:
        raise IndexError(f"Out of range: windows {bad_w} (valid 0..{n-1}), channels {bad_c} (valid 0..{c-1})")
    idx = np.ix_(windows, np.arange(h), channels)
    return {
        "actual": actual[idx], "pred": pred[idx],
        "first": actual[0].copy(), "last": actual[-1].copy(), "n": n,
    }


# ----------------------------------------------------------------------- dataset
def load_dataset(dataset: str, data_dir=None) -> pd.DataFrame:
    """Wide dataframe [time, channels], channel order preserved. Accepts TFB long or wide CSVs."""
    path = Path(data_dir) if data_dir else config.DATA_DIR
    path = path / f"{dataset}.csv"
    df = pd.read_csv(path)
    if {"date", "data", "cols"}.issubset(df.columns):
        dates = df["date"].drop_duplicates().tolist()
        chans = df["cols"].drop_duplicates().tolist()
        df = df.pivot(index="date", columns="cols", values="data").reindex(index=dates, columns=chans)
    else:
        df = df.set_index(df.columns[0])
    return df


def locate_test_start(values: np.ndarray, first: np.ndarray, last: np.ndarray, n: int) -> int:
    """Row of the dataset where the first test window's target begins.

    Found by matching the saved ground truth against the dataset (first and last window must both
    match), so no assumption about TFB's split arithmetic is needed.
    """
    h, c = first.shape
    if values.shape[1] != c:
        raise ValueError(f"Dataset has {values.shape[1]} channels but results have {c}")
    tol = dict(rtol=1e-4, atol=1e-6)
    candidates = np.flatnonzero(np.isclose(values[: len(values) - h + 1, 0], first[0, 0], **tol))
    for s in candidates:
        if not np.allclose(values[s:s + h], first, equal_nan=True, **tol):
            continue
        end = s + n - 1
        if end + h <= len(values) and np.allclose(values[end:end + h], last, equal_nan=True, **tol):
            return int(s)
    raise ValueError(
        "Could not align the saved ground truth with the dataset CSV. Either the dataset path/file "
        "differs from the one used in the run, or the saved arrays are not on the raw data scale."
    )

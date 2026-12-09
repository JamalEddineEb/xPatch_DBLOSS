#!/usr/bin/env python3
"""Build results/index.csv: one row per training run found under result/runs/.

This is the single source of truth for every figure. Each row records the full
run configuration (taken from the archive itself, not from the folder name) and
its test metrics. Plot scripts must read numbers from this index only.

Only the first chunk of each archive is decompressed (metadata + metrics come
before the large prediction columns), and unchanged archives are reused from
the previous index, so re-running is cheap.

    python scripts/index_results.py            # incremental
    python scripts/index_results.py --full     # rescan everything
"""

import argparse
import csv
import io
import json
import sys
import tarfile
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULT_ROOT = PROJECT_ROOT / "result" / "runs"   # written by experiments/run_one.py
INDEX_PATH = PROJECT_ROOT / "results" / "index.csv"

HEAD_BYTES = 256 * 1024

# Validation quantity behind each `select_on` value; must match SELECT_KEYS in
# ts_benchmark/baselines/deep_forecasting_model_base.py (not imported: that pulls in torch).
SELECT_KEYS = {"loss": "val_loss", "mse": "val_global_mse", "mae": "val_global_mae"}

# Former names of losses, mapped to their current name.
LOSS_ALIASES = {"ArctanDBLossV2": "ArctanDBLoss"}
# Hyper-parameters that some runs were submitted with but that no longer exist
# (the code ignores them), dropped so those runs match the current design.
OBSOLETE_HP = ("early_stop_metric",)


METRICS = ["mse_norm", "mae_norm", "mse", "mae"]
# Hyper-parameters promoted to their own columns. Everything else stays in hp_json.
HP_COLS = ["loss", "alpha", "beta", "seq_len", "d_model", "d_ff", "lr", "batch_size",
           "e_layers", "n_headers", "patch_len", "stride", "num_epochs", "patience"]

csv.field_size_limit(sys.maxsize)


def read_archive(path: Path) -> dict:
    """Read one result archive: configuration, test metrics, and validation metrics at the checkpoint epoch."""
    with tarfile.open(path, "r:gz") as tar:
        member = tar.next()  # single-member archives; avoids scanning the whole gzip
        while member is not None and not member.name.endswith(".csv"):
            member = tar.next()
        head = tar.extractfile(member).read(HEAD_BYTES).decode("utf-8", errors="replace")
    header, row = list(csv.reader(io.StringIO(head)))[:2]
    rec = dict(zip(header, row))
    hp = json.loads(rec["model_params"])
    strat = json.loads(rec["strategy_args"])
    created = pd.to_datetime(int(path.name.split(".")[1]), unit="s")  # xPatch.<unix_ts>.<host>...
    loss_as_run = hp.get("loss", "MSE")
    if "loss" in hp:
        hp["loss"] = LOSS_ALIASES.get(hp["loss"], hp["loss"])
    for k in OBSOLETE_HP:
        hp.pop(k, None)
    # actual_data is "0" when the run was saved with --save-true-pred False.
    pred_field = rec.get("actual_data", "")
    meta_path = path.parent / "run_meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    # Per-epoch validation metrics, written next to the archive by experiments/run_one.py.
    # The checkpoint used for testing is the (last) epoch with the lowest value of the
    # quantity the run was early-stopped on (`select_on`: its own loss by default, or
    # validation MSE / MAE; EarlyStopping in deep_forecasting_model_base.py, where ties
    # count as improvements).
    val = {}
    diags = sorted((path.parent / "diagnostics").glob("*.json"))
    if diags:
        hist = json.loads(diags[0].read_text())
        if hist:
            key = SELECT_KEYS[hp.get("select_on", "loss")]
            vl = [e[key] for e in hist]
            k = max(i for i, v in enumerate(vl) if v == min(vl))
            val = {"val_mse_ckpt": hist[k]["val_global_mse"], "val_mae_ckpt": hist[k]["val_global_mae"],
                   "val_season_mae_ckpt": hist[k].get("val_season_mae"),
                   "val_trend_mae_ckpt": hist[k].get("val_trend_mae"),
                   "ckpt_epoch": hist[k]["epoch"], "n_epochs": len(hist)}
    out = {
        "path": str(path.relative_to(PROJECT_ROOT)),
        "created_utc": created.isoformat(),
        "git_commit": meta.get("git_commit"),
        "git_dirty": meta.get("git_dirty"),
        "mtime": path.stat().st_mtime,
        "dataset": rec["file_name"][:-4] if rec["file_name"].endswith(".csv") else rec["file_name"],
        "horizon": int(strat["horizon"]),
        "seed": strat.get("seed"),
        "model": rec["model_name"],
        "fit_time_s": float(rec["fit_time"]) if rec.get("fit_time") else None,
        "has_predictions": pred_field not in ("", "0"),
        "hp_json": json.dumps(hp, sort_keys=True),
        "loss_as_run": loss_as_run,
        "val_mse_ckpt": val.get("val_mse_ckpt"),
        "val_mae_ckpt": val.get("val_mae_ckpt"),
        "val_season_mae_ckpt": val.get("val_season_mae_ckpt"),
        "val_trend_mae_ckpt": val.get("val_trend_mae_ckpt"),
        "ckpt_epoch": val.get("ckpt_epoch"),
        "n_epochs": val.get("n_epochs"),
    }
    out["loss"] = hp.get("loss", "MSE")
    for k in HP_COLS[1:]:
        out[k] = hp.get(k)
    for k in METRICS:
        out[k] = float(rec[k])
    return out


def main():
    """Scan result/ and write results/index.csv (incremental unless --full)."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true", help="ignore the existing index")
    args = ap.parse_args()

    cached = {}
    if INDEX_PATH.exists() and not args.full:
        for r in pd.read_csv(INDEX_PATH).to_dict("records"):
            cached[r["path"]] = r

    archives = sorted(RESULT_ROOT.rglob("*.csv.tar.gz"))
    rows, errors, reused = [], [], 0
    for i, p in enumerate(archives, 1):
        rel = str(p.relative_to(PROJECT_ROOT))
        c = cached.get(rel)
        if c is not None and abs(c["mtime"] - p.stat().st_mtime) < 1e-6:
            rows.append(c)
            reused += 1
            continue
        try:
            rows.append(read_archive(p))
        except Exception as e:  # keep going; report at the end
            errors.append((rel, repr(e)[:200]))
        if i % 50 == 0:
            print(f"  {i}/{len(archives)}", flush=True)

    if not rows:
        for rel, err in errors[:10]:
            print(f"  [unreadable] {rel}: {err}")
        sys.exit("No archive could be read.")
    df = pd.DataFrame(rows)
    # The same archive was copied into several folders (e.g. result/sensitivity and
    # result/result/sensitivity). Keep one row per archive file name.
    df["_fn"] = df.path.str.split("/").str[-1]
    df = df.sort_values("path").drop_duplicates("_fn", keep="first").drop(columns="_fn")
    cols = ["dataset", "horizon", "loss"] + HP_COLS[1:] + ["seed"] + METRICS + \
           ["val_mse_ckpt", "val_mae_ckpt", "val_season_mae_ckpt", "val_trend_mae_ckpt", "ckpt_epoch", "n_epochs", "created_utc", "git_commit", "git_dirty", "loss_as_run", "fit_time_s",
            "has_predictions", "model", "hp_json", "path", "mtime"]
    df = df[cols].sort_values(["dataset", "horizon", "loss", "alpha", "beta", "path"])
    INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(INDEX_PATH, index=False)
    print(f"Indexed {len(df)} runs ({reused} reused) -> {INDEX_PATH.relative_to(PROJECT_ROOT)}")
    for rel, err in errors:
        print(f"  [unreadable] {rel}: {err}")


if __name__ == "__main__":
    main()

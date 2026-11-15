#!/usr/bin/env python3
"""
Hyperparameter Sensitivity Experiment Orchestrator for xPatch with Decomposition Losses.
Runs alpha and beta sensitivity sweeps across the 3 smallest benchmark datasets (ETTh1, ETTh2, ETTm2)
and benchmarks against Pure Arctan loss. Dispatches jobs dynamically across available GPUs.
"""

import os
import sys
import time
import json
import glob
import argparse
import subprocess
import multiprocessing as mp
from pathlib import Path
from typing import List, Dict, Any, Optional

PYTHON_EXEC = "/speed-scratch/j_elbeti/myconda/bin/python"
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_GPUS = [2, 3, 5]

ALPHAS_10 = [0.01, 0.03, 0.05, 0.08, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50]
BETAS_10 = [0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90]

NOMINAL_ALPHA = 0.08
NOMINAL_BETA = 0.50

def build_task_list(
    datasets: List[str],
    horizons: List[int],
    losses: List[str],
    alphas: List[float],
    betas: List[float],
    nominal_alpha: float = NOMINAL_ALPHA,
    nominal_beta: float = NOMINAL_BETA,
    include_baseline: bool = True,
    save_dir: str = "result/sensitivity",
) -> List[Dict[str, Any]]:
    tasks = []
    task_keys_seen = set()

    for ds in datasets:
        for h in horizons:
            # 1. Baseline Pure Arctan
            if include_baseline:
                key = (ds, h, "ArctanLoss", None, None)
                if key not in task_keys_seen:
                    task_keys_seen.add(key)
                    tasks.append({
                        "dataset": ds,
                        "horizon": h,
                        "loss": "ArctanLoss",
                        "alpha": None,
                        "beta": None,
                        "sweep_type": "baseline",
                        "save_path": f"{save_dir}/{ds}/Arctan_baseline_h{h}",
                    })

            for loss in losses:
                # 2. Alpha sensitivity sweep (fix beta = nominal_beta)
                for a in alphas:
                    key = (ds, h, loss, round(a, 4), round(nominal_beta, 4))
                    if key not in task_keys_seen:
                        task_keys_seen.add(key)
                        tasks.append({
                            "dataset": ds,
                            "horizon": h,
                            "loss": loss,
                            "alpha": round(a, 4),
                            "beta": round(nominal_beta, 4),
                            "sweep_type": "alpha_sweep",
                            "save_path": f"{save_dir}/{ds}/{loss}_alpha{a:.4f}_beta{nominal_beta:.2f}_h{h}",
                        })

                # 3. Beta sensitivity sweep (fix alpha = nominal_alpha)
                for b in betas:
                    key = (ds, h, loss, round(nominal_alpha, 4), round(b, 4))
                    if key not in task_keys_seen:
                        task_keys_seen.add(key)
                        tasks.append({
                            "dataset": ds,
                            "horizon": h,
                            "loss": loss,
                            "alpha": round(nominal_alpha, 4),
                            "beta": round(b, 4),
                            "sweep_type": "beta_sweep",
                            "save_path": f"{save_dir}/{ds}/{loss}_alpha{nominal_alpha:.4f}_beta{b:.2f}_h{h}",
                        })

    return tasks


def is_task_completed(task: Dict[str, Any]) -> bool:
    save_path = PROJECT_ROOT / task["save_path"]
    reports = list(save_path.glob("*test_report*.csv"))
    if not reports:
        # Check in root result folder if needed
        alt_path = PROJECT_ROOT / "result" / task["save_path"]
        reports = list(alt_path.glob("*test_report*.csv"))
    return len(reports) > 0


def worker_loop(
    gpu_id: int,
    task_queue: mp.Queue,
    progress_counter: mp.Value,
    total_tasks: int,
    skip_existing: bool,
    log_dir: Path,
):
    # Set CUDA environment for this worker process
    worker_env = os.environ.copy()
    worker_env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    # Ensure memory limit is not restricted
    worker_env["PYTHONUNBUFFERED"] = "1"

    while True:
        try:
            task = task_queue.get(timeout=2)
        except Exception:
            break

        ds = task["dataset"]
        h = task["horizon"]
        loss = task["loss"]
        a = task["alpha"]
        b = task["beta"]
        sweep_type = task["sweep_type"]
        save_path = task["save_path"]

        with progress_counter.get_lock():
            current_idx = progress_counter.value + 1
            progress_counter.value = current_idx

        task_name = f"{ds}_h{h}_{loss}"
        if a is not None:
            task_name += f"_a{a}"
        if b is not None:
            task_name += f"_b{b}"

        if skip_existing and is_task_completed(task):
            print(f"[{current_idx}/{total_tasks}] [GPU {gpu_id}] SKIP (already done): {task_name}", flush=True)
            continue

        print(f"[{current_idx}/{total_tasks}] [GPU {gpu_id}] START: {task_name} ({sweep_type})", flush=True)
        t0 = time.time()

        # Architecture params per horizon
        if h == 96:
            hp_dict = {
                "dataset": ds,
                "loss": loss,
                "horizon": h,
                "d_ff": 2048,
                "d_model": 512,
                "e_layers": 1,
                "factor": 3,
                "n_headers": 2,
                "norm": True,
                "seq_len": 96,
            }
        else:
            hp_dict = {
                "dataset": ds,
                "loss": loss,
                "horizon": h,
                "d_ff": 512,
                "d_model": 128,
                "norm": True,
                "seq_len": 512,
            }

        if a is not None:
            hp_dict["alpha"] = a
        if b is not None:
            hp_dict["beta"] = b

        strategy_dict = {"horizon": h}

        cmd = [
            PYTHON_EXEC, "-u", "./scripts/run_benchmark.py",
            "--config-path", "config/rolling_forecast_config.json",
            "--data-name-list", f"{ds}.csv",
            "--strategy-args", json.dumps(strategy_dict),
            "--model-name", "xPatch.xPatch",
            "--model-hyper-params", json.dumps(hp_dict),
            "--gpus", "0",
            "--num-workers", "1",
            "--timeout", "60000",
            "--save-true-pred", "False",
            "--save-path", save_path,
        ]

        task_log_file = log_dir / f"{task_name}.log"
        with open(task_log_file, "w") as lf:
            res = subprocess.run(
                cmd,
                cwd=PROJECT_ROOT,
                env=worker_env,
                stdout=lf,
                stderr=subprocess.STDOUT,
            )

        elapsed = time.time() - t0
        if res.returncode == 0:
            print(f"[{current_idx}/{total_tasks}] [GPU {gpu_id}] SUCCESS: {task_name} in {elapsed:.1f}s", flush=True)
        else:
            print(f"[{current_idx}/{total_tasks}] [GPU {gpu_id}] FAILED (exit code {res.returncode}): {task_name} in {elapsed:.1f}s! See {task_log_file}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Run Sensitivity Experiments for xPatch Decomposition Loss")
    parser.add_argument("--datasets", nargs="+", default=["ETTh1", "ETTh2", "ETTm2"],
                        help="Datasets to evaluate (default: ETTh1 ETTh2 ETTm2)")
    parser.add_argument("--horizons", nargs="+", type=int, default=[96],
                        help="Forecast horizons (default: 96)")
    parser.add_argument("--losses", nargs="+", default=["ArctanDBLoss"],
                        help="Loss functions to evaluate (default: ArctanDBLoss)")
    parser.add_argument("--gpus", nargs="+", type=int, default=DEFAULT_GPUS,
                        help=f"List of GPU IDs to use concurrently (default: {DEFAULT_GPUS})")
    parser.add_argument("--alphas", nargs="+", type=float, default=ALPHAS_10,
                        help="10 values of alpha smoothing factor")
    parser.add_argument("--betas", nargs="+", type=float, default=BETAS_10,
                        help="10 values of beta decomposition loss weight")
    parser.add_argument("--nominal-alpha", type=float, default=NOMINAL_ALPHA,
                        help="Nominal alpha when sweeping beta")
    parser.add_argument("--nominal-beta", type=float, default=NOMINAL_BETA,
                        help="Nominal beta when sweeping alpha")
    parser.add_argument("--no-baseline", action="store_true",
                        help="Do not run Pure Arctan baseline")
    parser.add_argument("--no-skip", action="store_true",
                        help="Rerun tasks even if already completed")
    parser.add_argument("--save-dir", type=str, default="result/sensitivity",
                        help="Relative directory to save experiment outputs")
    args = parser.parse_args()

    # Pre-flight ulimit adjustment
    try:
        import resource
        resource.setrlimit(resource.RLIMIT_DATA, (resource.RLIM_INFINITY, resource.RLIM_INFINITY))
    except Exception as e:
        pass

    log_dir = PROJECT_ROOT / "logs" / "sensitivity"
    log_dir.mkdir(parents=True, exist_ok=True)

    tasks = build_task_list(
        datasets=args.datasets,
        horizons=args.horizons,
        losses=args.losses,
        alphas=args.alphas,
        betas=args.betas,
        nominal_alpha=args.nominal_alpha,
        nominal_beta=args.nominal_beta,
        include_baseline=not args.no_baseline,
        save_dir=args.save_dir,
    )

    total_tasks = len(tasks)
    print("=" * 80)
    print("=== XPATCH HYPERPARAMETER SENSITIVITY EXPERIMENT SUITE ===")
    print("=" * 80)
    print(f"Datasets:        {args.datasets}")
    print(f"Horizons:        {args.horizons}")
    print(f"Loss Functions:  {args.losses}")
    print(f"Alphas (10):     {args.alphas} (Nominal: {args.nominal_alpha})")
    print(f"Betas (10):      {args.betas} (Nominal: {args.nominal_beta})")
    print(f"GPUs available:  {args.gpus}")
    print(f"Total Tasks:     {total_tasks}")
    print(f"Log Directory:   {log_dir}")
    print("=" * 80, flush=True)

    task_queue = mp.Queue()
    for t in tasks:
        task_queue.put(t)

    progress_counter = mp.Value("i", 0)
    workers = []

    for gpu_id in args.gpus:
        p = mp.Process(
            target=worker_loop,
            args=(
                gpu_id,
                task_queue,
                progress_counter,
                total_tasks,
                not args.no_skip,
                log_dir,
            ),
        )
        p.start()
        workers.append(p)

    for p in workers:
        p.join()

    print("\n" + "=" * 80)
    print("=== All Sensitivity Experiments Completed Successfully! ===")
    print("=" * 80, flush=True)


if __name__ == "__main__":
    main()

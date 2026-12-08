#!/usr/bin/env python3
"""Train and evaluate every run of the experiment design (experiments/specs.py).

    python experiments/run_experiments.py                  # list the runs to do
    python experiments/run_experiments.py --run --gpus 0   # run them; one run per listed GPU

Runs run in parallel, one per GPU, with logs in logs/runs_<time>/. Runs that
already have a result in results/index.csv are skipped, so the command can be
repeated after an interruption (re-index first: python scripts/index_results.py).
"""

import argparse
from dataclasses import replace
import json
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
from experiments import specs  # noqa: E402
from results_lib import Results  # noqa: E402

LOG_ROOT = PROJECT_ROOT / "logs"


def missing_runs(R: Results):
    """Runs of the design that are not (fully) available in the index."""
    todo = {}
    for r in specs.all_runs():                  # one task per identity, with the strictest requirements
        if R.find(r) is None:
            k = r.key()
            o = todo.get(k)
            todo[k] = r if o is None else replace(o, need_predictions=o.need_predictions or r.need_predictions,
                                                   need_validation=o.need_validation or r.need_validation)
    return list(todo.values())


def estimate_minutes(index, run):
    """Median training time of indexed runs with the same dataset and horizon, if any."""
    same = index[(index.dataset == run.dataset) & (index.horizon == run.horizon)].fit_time_s.dropna()
    return same.median() / 60 if not same.empty else None


def write_tasks(runs, job_dir: Path) -> Path:
    """One JSON task per line, read by experiments/run_one.py."""
    job_dir.mkdir(parents=True, exist_ok=True)
    task_file = job_dir / "tasks.jsonl"
    task_file.write_text("\n".join(json.dumps({
        "hp": r.hp(), "seed": r.seed, "save_path": r.save_path(), "need_predictions": r.need_predictions,
    }) for r in runs) + "\n")
    return task_file


def run_local(task_file: Path, n_tasks: int, gpus, log_dir: Path):
    """Run all tasks, one at a time per GPU; returns the number of failed tasks."""
    todo = queue.Queue()
    for i in range(n_tasks):
        todo.put(i)
    failed, lock = [], threading.Lock()

    def worker(gpu):
        while True:
            try:
                i = todo.get_nowait()
            except queue.Empty:
                return
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
            with open(log_dir / f"{i}.log", "w") as log:
                rc = subprocess.run([sys.executable, "-u", str(PROJECT_ROOT / "experiments" / "run_one.py"),
                                     str(task_file), str(i)], env=env, stdout=log, stderr=subprocess.STDOUT).returncode
            with lock:
                if rc != 0:
                    failed.append(i)
                print(f"  [{'FAIL' if rc else 'done'}] task {i} on GPU {gpu}"
                      f"{'  (see ' + str(log_dir / f'{i}.log') + ')' if rc else ''}", flush=True)

    threads = [threading.Thread(target=worker, args=(g,)) for g in gpus]
    for k, t in enumerate(threads):      # stagger starts: simultaneous CUDA initialisation can fail
        if k:
            time.sleep(20)
        t.start()
    for t in threads:
        t.join()
    return len(failed)


def main():
    """List the runs to do; with --run, execute them."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="store_true", help="actually run (default: dry run)")
    ap.add_argument("--gpus", nargs="+", default=["0"], help="GPU ids to use, one run per GPU")
    args = ap.parse_args()

    R = Results(require=False)
    todo = missing_runs(R)
    R.missing = []
    est = [estimate_minutes(R.all, r) for r in todo]
    known = [e for e in est if e is not None]
    print(f"{len(todo)} run(s) to do" + (f" (~{sum(known) / 60:.1f} GPU-hours of training for "
                                          f"{len(known)} with a time estimate)" if known else "") + ":")
    for r, e in zip(todo, est):
        print(f"  {r.dataset:9s} H{r.horizon:<4d} seed {r.seed}  {r.label():28s}"
              f"{'' if e is None else f'  ~{e:4.1f} min'}{'  [saves forecasts]' if r.need_predictions else ''}")
    if not args.run or not todo:
        if todo:
            print("\nDry run. Add --run (and --gpus ...) to execute.")
        return

    log_dir = LOG_ROOT / f"runs_{time.strftime('%Y%m%d_%H%M%S')}"
    task_file = write_tasks(todo, log_dir)
    n_failed = run_local(task_file, len(todo), args.gpus, log_dir)
    print(f"Finished: {len(todo) - n_failed} succeeded, {n_failed} failed. "
          "Next: python scripts/index_results.py && python scripts/assess_losses.py")
    sys.exit(1 if n_failed else 0)


if __name__ == "__main__":
    main()

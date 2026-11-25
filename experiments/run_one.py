#!/usr/bin/env python3
"""Run one spec'd benchmark run (one line of a task file). Used by SLURM array jobs.

    python experiments/run_one.py TASK_FILE [LINE_NO]   # LINE_NO defaults to $SLURM_ARRAY_TASK_ID

After a successful run, writes run_meta.json (git commit, dirty flag, job id)
next to the result archive so scripts/index_results.py can attribute it to the
exact code version.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def git(*args):
    """Run a git command in the project root and return its stdout."""
    return subprocess.run(["git", *args], cwd=PROJECT_ROOT, capture_output=True, text=True).stdout.strip()


def main():
    """Run the task on line LINE_NO of TASK_FILE, then write run_meta.json."""
    task_file = Path(sys.argv[1])
    line_no = int(sys.argv[2]) if len(sys.argv) > 2 else int(os.environ["SLURM_ARRAY_TASK_ID"])
    task = json.loads(task_file.read_text().splitlines()[line_no])

    save_dir = PROJECT_ROOT / "result" / task["save_path"]
    if list(save_dir.glob("*.csv.tar.gz")):
        print(f"Already done: {save_dir}")
        return

    cmd = [
        sys.executable, "-u", str(PROJECT_ROOT / "scripts" / "run_benchmark.py"),
        "--config-path", str(PROJECT_ROOT / "config" / "rolling_forecast_config.json"),
        "--data-name-list", f"{task['hp']['dataset']}.csv",
        "--strategy-args", json.dumps({"horizon": task["hp"]["horizon"], "seed": task["seed"]}),
        "--model-name", "xPatch.xPatch",
        "--model-hyper-params", json.dumps(task["hp"]),
        "--gpus", "0",
        "--num-workers", "1",
        "--timeout", "60000",
        "--save-true-pred", "True" if task["need_predictions"] else "False",
        "--save-path", task["save_path"],
    ]
    print("Running:", " ".join(cmd), flush=True)
    # Run from inside the run's own folder: the training code writes a
    # cwd-relative diagnostics/<dataset>_<loss>_b<beta>_h<H>.json whose name omits
    # alpha, so concurrent runs would otherwise overwrite each other's (and the
    # tracked) diagnostics files. Everything else uses absolute paths.
    save_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONPATH=str(PROJECT_ROOT))
    subprocess.run(cmd, cwd=save_dir, env=env, check=True)

    if not list(save_dir.glob("*.csv.tar.gz")):
        sys.exit(f"Run finished but no archive in {save_dir}")
    meta = {
        "git_commit": git("rev-parse", "HEAD"),
        "git_dirty": bool(git("status", "--porcelain", "--", "ts_benchmark", "scripts/run_benchmark.py", "config")),
        # Exact uncommitted code changes, so a dirty-tree run can still be reproduced.
        "git_diff": git("diff", "HEAD", "--", "ts_benchmark", "scripts/run_benchmark.py", "config"),
        "slurm_job": f"{os.environ.get('SLURM_ARRAY_JOB_ID', '')}_{os.environ.get('SLURM_ARRAY_TASK_ID', '')}",
        "task": task,
    }
    (save_dir / "run_meta.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()

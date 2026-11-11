import subprocess
import json
import sys
from pathlib import Path
import pandas as pd

dataset = "ETTh2"
horizon = 96
hp = {
    "d_ff": 2048,
    "d_model": 512,
    "e_layers": 1,
    "factor": 3,
    "n_headers": 2,
    "norm": True,
    "seq_len": 96,
    "alpha": 0.08,
    "beta": 0.5,
    "aux_weight": 0.2,
    "loss": "InternalDecomp",
    "horizon": 96,
}

strategy_args = {"horizon": horizon}
save_path = f"ab/InternalDecomp/{dataset}"

cmd = [
    sys.executable,
    "./scripts/run_benchmark.py",
    "--config-path", "rolling_forecast_config.json",
    "--data-name-list", f"{dataset}.csv",
    "--strategy-args", json.dumps(strategy_args),
    "--model-name", "xPatch.xPatch",
    "--model-hyper-params", json.dumps(hp),
    "--gpus", "0",
    "--num-workers", "1",
    "--timeout", "60000",
    "--save-true-pred", "True",
    "--save-path", save_path,
]

print(f"=== TESTING InternalDecomp (aux_weight=0.2, alpha=0.08, beta=0.5) on {dataset} H={horizon} ===")
proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

if proc.returncode != 0:
    print("Error during execution:")
    print(proc.stdout[-800:])
else:
    print("Run completed successfully!")
    res_dir = Path("result") / save_path
    reports = list(res_dir.glob("test_report.*.csv"))
    if reports:
        latest = max(reports, key=lambda p: p.stat().st_mtime)
        df = pd.read_csv(latest)
        val_col = [c for c in df.columns if c not in ("strategy_args", "metric_name")][0]
        
        metrics = dict(zip(df["metric_name"], df[val_col]))
        print(f"\n=======================================================")
        print(f"INTERNAL DECOMP RESULT: MSE={metrics.get('mse_norm', -1):.5f}, MAE={metrics.get('mae_norm', -1):.5f}")
        print(f"BASELINE ARCTAN:       MSE=0.28490, MAE=0.33168")
        print(f"ORIGINAL DBLOSS:       MSE=0.28787, MAE=0.33266")
        print(f"=======================================================")

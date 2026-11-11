import sys
from pathlib import Path
import pandas as pd

save_path = sys.argv[1] if len(sys.argv) > 1 else "ab/InternalDecomp/ETTh2"
res_dir = Path("result") / save_path
reports = list(res_dir.glob("test_report.*.csv"))
if reports:
    latest = max(reports, key=lambda p: p.stat().st_mtime)
    df = pd.read_csv(latest)
    val_col = [c for c in df.columns if c not in ("strategy_args", "metric_name")][0]
    metrics = dict(zip(df["metric_name"], df[val_col]))
    print("\n" + "=" * 55)
    print(f"RUN RESULT ({save_path}): MSE={metrics.get('mse_norm', -1):.5f}, MAE={metrics.get('mae_norm', -1):.5f}")
    print("BASELINE ARCTAN:       MSE=0.28490, MAE=0.33168")
    print("ORIGINAL DBLOSS:       MSE=0.28787, MAE=0.33266")
    print("=" * 55)
else:
    print(f"No report found in {res_dir}")

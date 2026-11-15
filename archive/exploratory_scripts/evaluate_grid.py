#!/usr/bin/env python3
import glob
import pandas as pd
import json

def find_metric(base_dir, ds, h):
    pat = f"{base_dir}/{ds}/*test_report*.csv"
    files = glob.glob(pat)
    for f in sorted(files, reverse=True):
        try:
            df = pd.read_csv(f)
            strat = json.loads(df["strategy_args"].iloc[0])
            if strat.get("horizon") == h:
                mse = df[df["metric_name"] == "mse_norm"].iloc[0, 2]
                mae = df[df["metric_name"] == "mae_norm"].iloc[0, 2]
                return float(mse), float(mae)
        except Exception:
            pass
    return None, None

def main():
    datasets = ["ETTh1", "ETTh2", "ETTm1", "ETTm2"]
    horizons = [96, 192]

    models = [
        ("Pure Arctan", "result/Arctan"),
        ("Orig DBLoss (b=0.80)", "result/ab/DBLoss_b0.80"),
        ("ArctanDBLoss (b=0.80)", "result/ab/ArctanDBLoss_b0.80"),
        ("ArctanDBLoss (b=0.90)", "result/ab/ArctanDBLoss_b0.90"),
    ]

    print("=" * 95)
    print(f"{'DATASET':<8} | {'HORIZON':<7} | {'METRIC':<6} | {'Pure Arctan':<12} | {'Orig DBLoss (0.80)':<18} | {'ArctanDB (0.80)':<16} | {'ArctanDB (0.90)':<16}")
    print("=" * 95)

    for d in datasets:
        for h in horizons:
            row_mse = {}
            row_mae = {}
            for name, path in models:
                mse, mae = find_metric(path, d, h)
                row_mse[name] = f"{mse:.5f}" if mse is not None else "  ---  "
                row_mae[name] = f"{mae:.5f}" if mae is not None else "  ---  "
            print(f"{d:<8} | H={h:<5} | {'MSE':<6} | {row_mse['Pure Arctan']:<12} | {row_mse['Orig DBLoss (b=0.80)']:<18} | {row_mse['ArctanDBLoss (b=0.80)']:<16} | {row_mse['ArctanDBLoss (b=0.90)']:<16}")
            print(f"{'':<8} | {'':<7} | {'MAE':<6} | {row_mae['Pure Arctan']:<12} | {row_mae['Orig DBLoss (b=0.80)']:<18} | {row_mae['ArctanDBLoss (b=0.80)']:<16} | {row_mae['ArctanDBLoss (b=0.90)']:<16}")
            print("-" * 95)

if __name__ == "__main__":
    main()

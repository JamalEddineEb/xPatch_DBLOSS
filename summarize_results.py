#!/usr/bin/env python3
import glob
import tarfile
import io
import csv
import sys
import os

csv.field_size_limit(sys.maxsize)

def get_latest_result(tar_path):
    try:
        with tarfile.open(tar_path, 'r:gz') as tar:
            for m in tar.getmembers():
                if m.name.endswith('.csv'):
                    f = tar.extractfile(m)
                    reader = csv.DictReader(io.TextIOWrapper(f))
                    row = next(reader)
                    return {
                        'mse_norm': float(row.get('mse_norm', float('nan'))),
                        'mae_norm': float(row.get('mae_norm', float('nan'))),
                        'rmse_norm': float(row.get('rmse_norm', float('nan'))),
                        'horizon': int(row.get('pred_len', 96))
                    }
    except Exception as e:
        return None
    return None

def main():
    datasets = ['ETTh1', 'ETTh2', 'ETTm1', 'ETTm2', 'Weather', 'Electricity', 'Traffic', 'Solar']
    if len(sys.argv) > 1:
        datasets = sys.argv[1:]

    # Check available runs
    # Sources:
    # 1. Baseline Arctan: result/Arctan/{d}
    # 2. Vanilla DBLoss (beta=0.5): result/DBLoss/{d}
    # 3. Any ab/Beta_{b}/{d}
    beta_dirs = sorted(glob.glob("result/ab/Beta_*"))
    betas = [os.path.basename(b).replace("Beta_", "") for b in beta_dirs]

    print(f"\n{'='*85}")
    print(f"{'DATASET':<10} | {'METRIC':<6} | {'Pure Arctan':<12} | {'DBLoss (0.50)':<14} | " + " | ".join([f"Beta {b:<6}" for b in betas]))
    print(f"{'='*85}")

    for d in datasets:
        # Get Pure Arctan (h=96)
        arctan_files = sorted(glob.glob(f"result/Arctan/{d}/*.tar.gz"))
        arctan_res = None
        for f in arctan_files:
            r = get_latest_result(f)
            if r and r.get('horizon') == 96:
                arctan_res = r
                break

        # Get Vanilla DBLoss (h=96)
        dbloss_files = sorted(glob.glob(f"result/DBLoss/{d}/*.tar.gz"))
        dbloss_res = None
        for f in dbloss_files:
            r = get_latest_result(f)
            if r and r.get('horizon') == 96:
                dbloss_res = r
                break

        # Get Beta sweeps
        beta_res_map = {}
        for b in betas:
            bfiles = sorted(glob.glob(f"result/ab/Beta_{b}/{d}/*.tar.gz"))
            if bfiles:
                beta_res_map[b] = get_latest_result(bfiles[-1])
            else:
                beta_res_map[b] = None

        # Print MSE row
        arc_mse = f"{arctan_res['mse_norm']:.5f}" if arctan_res else "N/A"
        db_mse = f"{dbloss_res['mse_norm']:.5f}" if dbloss_res else "N/A"
        beta_mses = " | ".join([f"{(beta_res_map[b]['mse_norm']):.5f}" if beta_res_map[b] else "  ---  " for b in betas])
        print(f"{d:<10} | {'MSE':<6} | {arc_mse:<12} | {db_mse:<14} | {beta_mses}")

        # Print MAE row
        arc_mae = f"{arctan_res['mae_norm']:.5f}" if arctan_res else "N/A"
        db_mae = f"{dbloss_res['mae_norm']:.5f}" if dbloss_res else "N/A"
        beta_maes = " | ".join([f"{(beta_res_map[b]['mae_norm']):.5f}" if beta_res_map[b] else "  ---  " for b in betas])
        print(f"{'':<10} | {'MAE':<6} | {arc_mae:<12} | {db_mae:<14} | {beta_maes}")
        print(f"{'-'*85}")

if __name__ == "__main__":
    main()

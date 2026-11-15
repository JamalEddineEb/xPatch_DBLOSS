import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from pathlib import Path
from ts_benchmark.analyze_results.load import discover_runs, find_run, load_arrays

class EMA(nn.Module):
    def __init__(self, alpha):
        super(EMA, self).__init__()
        self.alpha = alpha

    def forward(self, x):
        _, t, _ = x.shape
        powers = torch.flip(torch.arange(t, dtype=torch.double, device=x.device), dims=(0,))
        weights = torch.pow((1 - self.alpha), powers)
        divisor = weights.clone()
        weights[1:] = weights[1:] * self.alpha
        weights = weights.reshape(1, t, 1)
        divisor = divisor.reshape(1, t, 1)
        x_d = torch.cumsum(x.double() * weights, dim=1)
        x_d = torch.div(x_d, divisor)
        return x_d.to(torch.float32)

class DECOMP(nn.Module):
    def __init__(self, alpha=0.08):
        super(DECOMP, self).__init__()
        self.ma = EMA(alpha)

    def forward(self, x):
        trend = self.ma(x)
        season = x - trend
        return season, trend

runs = discover_runs("result", ["Arctan", "DBLoss"])
decomp = DECOMP(alpha=0.08)

results = []
for ds in ["ETTh1", "ETTh2", "ETTm1", "ETTm2"]:
    for h in [96, 192, 336, 720]:
        ra = find_run(runs, "Arctan", ds, h)
        rd = find_run(runs, "DBLoss", ds, h)
        if not ra or not rd: 
            continue
        
        act, pred_a = load_arrays(ra)
        _, pred_d = load_arrays(rd)
        
        with torch.no_grad():
            t_a = torch.from_numpy(pred_a).float()
            t_d = torch.from_numpy(pred_d).float()
            
            s_a, tr_a = decomp(t_a)
            s_d, tr_d = decomp(t_d)
            
            # The User's Hybrid: Trend from Arctan + Season from DBLoss
            hybrid = (tr_a + s_d).numpy()
            
            mse_a = float(((pred_a - act) ** 2).mean())
            mse_d = float(((pred_d - act) ** 2).mean())
            mse_h = float(((hybrid - act) ** 2).mean())
            
            mae_a = float(np.abs(pred_a - act).mean())
            mae_d = float(np.abs(pred_d - act).mean())
            mae_h = float(np.abs(hybrid - act).mean())
            
            # Compare hybrid vs best of (Arctan, DBLoss)
            min_base = min(mse_a, mse_d)
            diff_vs_arctan = (mse_h - mse_a) / mse_a * 100.0
            diff_vs_dbloss = (mse_h - mse_d) / mse_d * 100.0
            
            winner = "HYBRID" if mse_h < min_base else ("ARCTAN" if mse_a < mse_d else "DBLOSS")
            
            results.append({
                "Dataset": ds, "H": h,
                "MSE_Arctan": mse_a, "MSE_DBLoss": mse_d, "MSE_Hybrid": mse_h,
                "Diff_vs_Arc_%": diff_vs_arctan,
                "MAE_Arctan": mae_a, "MAE_DBLoss": mae_d, "MAE_Hybrid": mae_h,
                "Winner": winner
            })

df = pd.DataFrame(results)
print("\n" + "="*80)
print(df.to_string(index=False))
print("="*80)

h_beats_arctan = (df["MSE_Hybrid"] < df["MSE_Arctan"]).sum()
h_beats_dbloss = (df["MSE_Hybrid"] < df["MSE_DBLoss"]).sum()
h_beats_both = (df["Winner"] == "HYBRID").sum()

print(f"\nHybrid beats Arctan in: {h_beats_arctan} / {len(df)} settings ({h_beats_arctan/len(df)*100:.1f}%)")
print(f"Hybrid beats DBLoss in: {h_beats_dbloss} / {len(df)} settings ({h_beats_dbloss/len(df)*100:.1f}%)")
print(f"Hybrid beats BOTH in:   {h_beats_both} / {len(df)} settings ({h_beats_both/len(df)*100:.1f}%)")

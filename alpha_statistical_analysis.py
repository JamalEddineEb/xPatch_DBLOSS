import pandas as pd
import numpy as np
from itertools import product

df = pd.read_csv("alpha_full_results.csv")
rows = []

for (dataset, horizon), group in df.groupby(
    ["dataset", "horizon"]
):
    for metric in ["test_mse", "test_mae"]:
        paired = group.pivot(
            index="seed",
            columns="loss_alpha",
            values=metric
        )

        assert len(paired) == 5
        assert not paired.isna().any().any()

        baseline = paired[0.08].to_numpy()
        candidate = paired[0.32].to_numpy()
        differences = baseline - candidate

        observed = abs(differences.mean())

        permutations = [
            abs((differences * np.array(signs)).mean())
            for signs in product([-1, 1], repeat=5)
        ]

        p_value = np.mean(
            np.array(permutations) >= observed - 1e-12
        )

        rows.append({
            "dataset": dataset,
            "horizon": horizon,
            "metric": metric,
            "baseline_mean": baseline.mean(),
            "candidate_mean": candidate.mean(),
            "baseline_std": baseline.std(ddof=1),
            "candidate_std": candidate.std(ddof=1),
            "improvement_pct": 100 * (
                baseline.mean() - candidate.mean()
            ) / baseline.mean(),
            "wins": int((differences > 0).sum()),
            "seeds": 5,
            "p_value": p_value
        })

results = pd.DataFrame(rows)
results.to_csv("alpha_statistical_analysis.csv", index=False)

print(results.to_string(index=False))
print("\nSaved: alpha_statistical_analysis.csv")

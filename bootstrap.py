"""Estimate the uncertainty of the RMSE reduction on the saved test forecasts."""
from pathlib import Path

import numpy as np
import pandas as pd

path = Path(__file__).parent / "results" / "predictions.csv"
p = pd.read_csv(path, parse_dates=["target_time"], index_col="target_time")
errors = p[["LightGBM", "Persistence"]].sub(p["Observed"], axis=0) ** 2
daily_errors = errors.groupby(errors.index.date).sum()

# Keep both forecasts together and resample whole days with replacement.
rng = np.random.default_rng(0)
reductions = []
for _ in range(2000):
    sample = rng.choice(len(daily_errors), size=len(daily_errors), replace=True)
    total = daily_errors.iloc[sample].sum()
    # Both RMSEs use the same hours, so their sample counts cancel in the ratio.
    reduction = 1 - np.sqrt(total["LightGBM"] / total["Persistence"])
    reductions.append(100 * reduction)

low, high = np.percentile(reductions, [2.5, 97.5])
print(f"95% day-bootstrap interval for RMSE reduction: {low:.2f}% to {high:.2f}%")

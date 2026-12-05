"""Optional check: reuse the 24-hour model settings at other forecast horizons."""
import pandas as pd
import matplotlib.pyplot as plt
from lightgbm import LGBMRegressor
from sklearn.metrics import mean_squared_error
from EDA import prepare_data, data_dir
from model_comparison import split_data, feature_sets, results_dir

comparison = pd.read_csv(results_dir / "comparison.csv")
best = comparison.loc[comparison.validation_rmse.idxmin()]
columns = feature_sets[best.features]
temperature = pd.read_csv(data_dir / "temperature.csv", parse_dates=["datetime"],
                          usecols=["datetime", "Vancouver"]).set_index("datetime").sort_index().asfreq("h").Vancouver

#Use same forecast start times for all horizons
X, _ = prepare_data()
targets = pd.DataFrame({h: temperature.shift(-h) for h in [6, 12, 24, 48]})
same_hour = {}
for h in targets:
    lag = (-h) % 24   # latest observation at the target hour
    same_hour[h] = (temperature.shift(lag) + temperature.shift(lag+24) + temperature.shift(lag+48)) / 3
valid = targets.notna().all(axis=1) & pd.DataFrame(same_hour).notna().all(axis=1)
X = X.loc[X.index.intersection(valid.index[valid])]
rows = []
for h in targets:
    y = targets.loc[X.index, h]
    X_train, X_test, y_train, y_test = split_data(X, y, h)
    model = LGBMRegressor(n_estimators=int(best.trees), verbosity=-1, n_jobs=2)
    model.fit(X_train[columns], y_train - X_train.t_now)
    train_time = X_train.index + pd.Timedelta(hours=h)
    test_time = X_test.index + pd.Timedelta(hours=h)
    climate = y_train.groupby([train_time.month, train_time.hour]).mean()
    keys = pd.MultiIndex.from_arrays([test_time.month, test_time.hour])
    forecasts = {"LightGBM": X_test.t_now + model.predict(X_test[columns]),
                 "Persistence": X_test.t_now, "Three-day mean": same_hour[h].loc[X_test.index],
                 "Climatology": climate.reindex(keys).to_numpy()}
    for name, forecast in forecasts.items():
        rows.append({"hours": h, "method": name, "rmse": mean_squared_error(y_test, forecast) ** 0.5})
scores = pd.DataFrame(rows).pivot(index="hours", columns="method", values="rmse")
scores.to_csv(results_dir / "horizons.csv")
scores.plot(marker="o")
plt.ylabel("RMSE (K)")
plt.xlabel("Forecast horizon (hours)")
plt.tight_layout()
plt.savefig(results_dir / "horizons.png")

# %%
import joblib
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error
from lightgbm import LGBMRegressor
from EDA import prepare_data
from model_comparison import split_data, feature_sets, results_dir, compare_models

#Feature selection and tree count using validation RMSE
if not (results_dir / "comparison.csv").exists():
    compare_models()
comparison = pd.read_csv(results_dir / "comparison.csv")
best = comparison.loc[comparison.validation_rmse.idxmin()]
columns = feature_sets[best.features]

# Split, train on the change, then add the predicted change to today's temperature
X, y = prepare_data()
X_train, X_test, y_train, y_test = split_data(X, y)
model = LGBMRegressor(n_estimators=int(best.trees), verbosity=-1, n_jobs=2)
model.fit(X_train[columns], y_train - X_train.t_now)
y_pred = X_test.t_now + model.predict(X_test[columns])
joblib.dump(model, results_dir / "lightgbm_model_temp_change.pkl")

#Comparison of all forecasts against the same observed temperatures
target_time = X_test.index + pd.Timedelta(hours=24)
train_time = X_train.index + pd.Timedelta(hours=24)
climatology = y_train.groupby([train_time.month, train_time.hour]).mean()
keys = pd.MultiIndex.from_arrays([target_time.month, target_time.hour])
predictions = pd.DataFrame({
    "Observed": y_test.to_numpy(), "Persistence": X_test.t_now.to_numpy(),
    "Three-day mean": X_test.t_mean_same_hour_3d.to_numpy(),
    "Climatology": climatology.reindex(keys).to_numpy(), "LightGBM": y_pred.to_numpy()
}, index=target_time)
predictions.index.name = "target_time"
predictions.to_csv(results_dir / "predictions.csv")
for name in predictions.columns.drop("Observed"):
    rmse = mean_squared_error(predictions.Observed, predictions[name]) ** 0.5
    print(f"{name} RMSE: {rmse:.3f} K")

#First complete test week
runs = predictions.index.to_series().diff().ne(pd.Timedelta(hours=1)).cumsum()
week = next(group.iloc[:168] for _, group in predictions.groupby(runs) if len(group) >= 168)
(week[["Observed", "LightGBM", "Persistence"]] - 273.15).plot(figsize=(9, 4))
plt.ylabel("Temperature (°C)")
plt.xlabel("Forecast target time")
plt.tight_layout()
plt.savefig(results_dir / "week.png")
plt.close()

#Which months and hours were difficult to predict?
squared_errors = predictions[["LightGBM", "Persistence"]].sub(predictions.Observed, axis=0) ** 2
for name, groups in [("month", target_time.month), ("hour", target_time.hour)]:
    errors = squared_errors.groupby(groups).mean() ** 0.5
    errors.plot.bar(figsize=(8, 4))
    plt.xlabel("Target " + name)
    plt.ylabel("RMSE (K)")
    plt.tight_layout()
    plt.savefig(results_dir / f"error_by_{name}.png")
    plt.close()

gain = pd.Series(model.booster_.feature_importance("gain"), index=columns)
gain.nlargest(10).sort_values().plot.barh()
plt.xlabel("LightGBM split gain")
plt.tight_layout()
plt.savefig(results_dir / "feature_importance.png")
plt.close()

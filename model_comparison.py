from pathlib import Path

import pandas as pd
from lightgbm import LGBMRegressor, early_stopping
from sklearn.model_selection import TimeSeriesSplit, train_test_split
from sklearn.metrics import mean_squared_error

from EDA import prepare_data

temperature = ["t_now", "t_lag_1h", "t_lag_24h", "t_hour", "t_month",
               "t_change_1h", "t_mean_24h", "t_mean_same_hour_3d"]
extended = temperature + ["t_lag_48h", "t_min_24h", "t_max_24h", "t_std_24h"]
pressure = extended + ["pressure", "pressure_change_6h"]
wind = pressure + ["humidity", "wind_speed", "wind_sin", "wind_cos"]
feature_sets = {
    "temperature": temperature, "extended temperature": extended, "add pressure": pressure,
    "add humidity and wind": wind, "add cyclic time": wind + ["hour_sin", "hour_cos", "month_sin", "month_cos"]
}
results_dir = Path(__file__).parent / "results"


def split_data(X, y, horizon=24):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)
    return X_train.iloc[:-horizon], X_test, y_train.iloc[:-horizon], y_test


def compare_models():
    X, y = prepare_data()
    X_train, X_test, y_train, y_test = split_data(X, y)
    change = y_train - X_train.t_now
    rows = []
    for name, columns in feature_sets.items():
        scores = []
        trees = []
        for train, val in TimeSeriesSplit(n_splits=3, gap=24).split(X_train):
            model = LGBMRegressor(n_estimators=500, verbosity=-1, n_jobs=2)
            model.fit(X_train.iloc[train][columns], change.iloc[train],
                      eval_set=[(X_train.iloc[val][columns], change.iloc[val])],
                      eval_metric="rmse", callbacks=[early_stopping(25, verbose=False)])
            pred = X_train.iloc[val].t_now + model.predict(X_train.iloc[val][columns])
            scores.append(mean_squared_error(y_train.iloc[val], pred) ** 0.5)
            trees.append(model.best_iteration_)
        n_trees = sorted(trees)[1]  #middle result from the three folds
        model = LGBMRegressor(n_estimators=n_trees, verbosity=-1, n_jobs=2)
        model.fit(X_train[columns], change)
        pred = X_test.t_now + model.predict(X_test[columns])
        rows.append({"features": name, "validation_rmse": sum(scores)/3,
                     "fold_trees": str(trees), "trees": n_trees,
                     "test_rmse": mean_squared_error(y_test, pred) ** 0.5})
    table = pd.DataFrame(rows)
    results_dir.mkdir(exist_ok=True)
    table.to_csv(results_dir / "comparison.csv", index=False)
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    compare_models()

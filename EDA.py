# %%
from pathlib import Path

import numpy as np
import pandas as pd

data_dir = Path(__file__).parent / "data"


def prepare_data(horizon=24):
    # Read the Vancouver column from each file and line up the hours
    df_temp = pd.read_csv(data_dir / "temperature.csv", parse_dates=["datetime"],
                          usecols=["datetime", "Vancouver"])
    df_temp = df_temp.set_index("datetime").sort_index().asfreq("h")
    for name in ["pressure", "humidity", "wind_speed", "wind_direction"]:
        weather = pd.read_csv(data_dir / f"{name}.csv", parse_dates=["datetime"],
                              usecols=["datetime", "Vancouver"])
        df_temp[name] = weather.set_index("datetime")["Vancouver"]

    #Target is the actual temperature measured at the forecast time in units of kelvin
    city_temp = df_temp["Vancouver"]
    y = city_temp.shift(-horizon)
    X = pd.DataFrame(index=df_temp.index)
    X["t_now"] = city_temp
    X["t_hour"] = X.index.hour
    X["t_month"] = X.index.month
    X["t_lag_1h"] = city_temp.shift(1)
    X["t_lag_24h"] = city_temp.shift(24)
    X["t_change_1h"] = city_temp.diff()
    X["t_mean_24h"] = city_temp.rolling(24).mean()
    X["t_mean_same_hour_3d"] = (city_temp + city_temp.shift(24) + city_temp.shift(48)) / 3

    #Include additional features to compare with temperature-only model
    X["t_lag_48h"] = city_temp.shift(48)
    X["t_min_24h"] = city_temp.rolling(24).min()
    X["t_max_24h"] = city_temp.rolling(24).max()
    X["t_std_24h"] = city_temp.rolling(24).std()
    X["pressure"] = df_temp.pressure.where(df_temp.pressure.between(950, 1060))
    X["pressure_change_6h"] = X.pressure.diff(6)
    X["humidity"] = df_temp.humidity
    X["wind_speed"] = df_temp.wind_speed
    X["wind_sin"] = np.sin(np.deg2rad(df_temp.wind_direction))
    X["wind_cos"] = np.cos(np.deg2rad(df_temp.wind_direction))
    X["hour_sin"] = np.sin(2 * np.pi * X.t_hour / 24)
    X["hour_cos"] = np.cos(2 * np.pi * X.t_hour / 24)
    X["month_sin"] = np.sin(2 * np.pi * X.t_month / 12)
    X["month_cos"] = np.cos(2 * np.pi * X.t_month / 12)

    keep = y.notna() & X.t_mean_same_hour_3d.notna()
    return X.loc[keep], y.loc[keep]


if __name__ == "__main__":
    X, y = prepare_data()
    print(X.head())
    print("Missing values per feature:")
    print(X.isna().sum())

#%%
import pandas as pd
import matplotlib.pyplot as plt

### EDA

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

df_temp = pd.read_csv(BASE_DIR / "data" / "temperature.csv")

# df_temp.head()
# df_temp.describe()
# df_temp.dtypes
# df_temp.info()

df_temp['datetime'] = pd.to_datetime(df_temp['datetime'])
df_temp = df_temp.sort_values(by="datetime", ascending=True)

city_temp = df_temp['Vancouver']
t = df_temp['datetime']

#Inspect Time-Temperature curve

# plt.plot(t, city_temp)
# plt.xlabel("Time t in a")
# plt.ylabel("Temperature T")
# plt.show()

#%%

### PREPROCESSING

missing_count = city_temp.isnull().sum()
print("Missing values:", missing_count)

#city_temp = city_temp.interpolate(method="linear", limit_area="inside")
df_temp["Vancouver"] = city_temp

#Drop rows where Vancouver is still missing

#df_temp = df_temp.dropna(subset="Vancouver")

#city_temp = df_temp["Vancouver"]
t = df_temp['datetime']


# %%

#Check if time series is hourly displayed

t_steps = t.diff()
print("Time steps: ", t_steps.value_counts())
#print(df_temp["Vancouver"].isna().sum()) #check that no value remain missing for prediction later

# %%

#Prepare training data

#Target:


df_temp["target_24h"] = city_temp.shift(-24)

df_temp["target_datetime"] = df_temp["datetime"].shift(-24)

#Feature variables:

df_temp["t_hour"] = df_temp["datetime"].dt.hour
df_temp["t_month"] = df_temp["datetime"].dt.month

df_temp["t_lag_1h"] = city_temp.shift(1) #temperature one hour ago
df_temp["t_lag_24h"] = city_temp.shift(24) #temperature 24 hours ago

df_temp["t_now"] = city_temp
df_temp["t_change_1h"] = df_temp["t_now"] - df_temp["t_lag_1h"]
df_temp["t_mean_24h"] = city_temp.rolling(24).mean()
df_temp["t_mean_same_hour_3d"] = (city_temp + city_temp.shift(24) + city_temp.shift(48)) / 3
#Shift causes new missing values which need to be removed
df_temp = df_temp.dropna(subset=["t_now", "t_lag_1h", "t_lag_24h", "target_24h", "t_hour", "t_month", "t_change_1h" ])

X = df_temp[["t_now", "t_lag_1h", "t_lag_24h", "t_hour", "t_month", "t_change_1h", "t_mean_24h", "t_mean_same_hour_3d"]]

y = df_temp["target_24h"]


# #%%

# #Pressure CSV

# df_pressure = pd.read_csv("../data/pressure.csv", usecols=["datetime", "Vancouver"], parse_dates=["datetime"])
                          
# df_pressure = df_pressure.rename(columns={"Vancouver": "pressure_now"})

# df_temp["pressure_now"] = df_temp["datetime"].map(df_pressure.set_index("datetime")["pressure_now"])

# df_temp["pressure_change_6h"] = df_temp["pressure_now"].diff(6)

# print(df_temp[["datetime", "pressure_now", "pressure_change_6h"]].dropna().head())



# # %%
# print(df_temp["pressure_change_6h"].abs().describe(percentiles=[0.95, 0.99, 0.999]))
# auffaellig = df_temp["pressure_change_6h"].abs() > 160
# print(df_temp.loc[auffaellig, ["datetime", "pressure_now", "pressure_change_6h"]].to_string(index=False))
# # %%

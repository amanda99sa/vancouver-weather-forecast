# Vancouver weather forecast

Can a model forecast tomorrow’s temperature in Vancouver better than a simple rule? I used hourly weather observations from 2012–2017 to predict the temperature in Vancouver 24 hours ahead. The model learns the change from the current temperature. To get tomorrow’s temperature, I add the predicted change to today’s measurement.

![First complete test week](results/week.png)

The model often tracks the persistence forecast during this week, adjusting it up or down.

## Results

| 24-hour forecast | Test RMSE (K) |
|---|---:|
| Current temperature | 2.282 |
| Same-hour average over three days | 2.538 |
| Training average by target month and hour | 3.488 |
| LightGBM | 2.093 |

LightGBM reduced RMSE by **8.25%** relative to the current temperature across 8,876 forecasts from 23 October 2016 to 28 October 2017. The approximate 95% interval was **4.46% to 11.93%** when resampling whole test days 2,000 times. This keeps hours within each day together and treats different days as independent. Weather can persist across days, so the interval may understate uncertainty.

LightGBM had lower RMSE for all 24 target hours when grouped by hour, and for 11 of 12 months when grouped by calendar month. November was the exception (2.48 K for LightGBM and 2.37 K for persistence). These results describe one city and one test period.

## What features were useful for the prediction?

| Features added in order | Validation RMSE | Test RMSE |
|---|---:|---:|
| Temperature, hour and month | 2.182 | 2.172 |
| Extra temperature history | 2.191 | 2.163 |
| Pressure and six-hour change | 2.181 | 2.146 |
| Humidity, wind speed and wind direction | 2.145 | 2.105 |
| Cyclic hour and month | 2.125 | 2.093 |

The first three feature sets were within about 0.01 K in validation RMSE. Adding humidity and wind brought a larger reduction, followed by another improvement from cyclic time features. The last feature set had the lowest average validation error. Early stopping selected 55, 19 and 103 trees in three expanding folds. The final model uses the middle value, 55. The validation folds also determine early stopping, so their scores can be optimistic. The final 20% of the observations form the test set. Each split has a 24-row gap so that training targets fall before the next period.

Hourly timestamps are aligned before computing lags. Missing targets are excluded. Pressure outside 950–1060 hPa is treated as missing. LightGBM handles missing input values. All baselines and models in the main table use the same test hours.

## Run

Install Python 3.12 and the packages below. Extract temperature.csv, pressure.csv, humidity.csv, wind_speed.csv and wind_direction.csv from the [Kaggle dataset](https://www.kaggle.com/datasets/selfishgene/historical-hourly-weather-data) into a folder called data beside the scripts.

```bash
pip install -r requirements.txt
python model_comparison.py
python model.py
python predict.py
```

Start reading with EDA.py (inputs and target), then model.py (training and comparison). Model comparisons use validation RMSE for selection. Running predict.py reproduces one saved-model prediction from the test period.

[Errors by month](results/error_by_month.png) · [Errors by hour](results/error_by_hour.png) · [Feature importance](results/feature_importance.png)

Optional: run `python horizons.py` to compare 6, 12, 24 and 48 hours. This experiment uses the same forecast origins across horizons and reuses the selected feature set and tree count. Its evaluation subset can differ from the main experiment. [Horizon comparison](results/horizons.png)

At 6 and 12 hours, persistence compares different times of day. The three-day average at the target hour is a stronger reference: about 2.54 K RMSE at both leads, compared with 1.60 K and 1.94 K for LightGBM.

To reproduce the uncertainty interval from the included predictions, run `python bootstrap.py`.

## Dataset Source and License

The weather data was obtained from OpenWeatherMap
and published by David Beniaguev on Kaggle:

[Historical Hourly Weather Data 2012–2017](https://www.kaggle.com/datasets/selfishgene/historical-hourly-weather-data)

The included temperature dataset is a subset
containing the timestamp and Vancouver temperature columns.

Database license:
[ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/)

Database contents license:
[DbCL 1.0](https://opendatacommons.org/licenses/dbcl/1-0/)

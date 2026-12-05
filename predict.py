import joblib
from EDA import prepare_data
from model_comparison import results_dir

model = joblib.load(results_dir / "lightgbm_model_temp_change.pkl")
X, y = prepare_data()
y_start = int(len(X) * 0.8)
X_start = X.iloc[[y_start]]
baseline = X_start["t_now"].iloc[0]
pred = baseline + model.predict(X_start[model.feature_name_])[0]

print(f"Predicted temperature: {pred:.2f} K")
print(f"Observed temperature: {y.iloc[y_start]:.2f} K")
print(f"Persistence baseline: {baseline:.2f} K")

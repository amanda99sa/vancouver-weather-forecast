import streamlit as st
import pandas as pd
import plotly.express as px
import joblib
import shap
import matplotlib.pyplot as plt

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(ROOT))

from EDA import prepare_data
from model_comparison import split_data
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error


# Page configuration

st.set_page_config(
    page_title="Vancouver Temperature Forecast",
    layout="wide"
)

st.markdown("""
<style>
    div[data-testid="stTabs"] button p {
        font-size: 18px !important;
        font-weight: 500 !important;
    }
</style>
""", unsafe_allow_html=True)
st.title("Vancouver Temperature Forecast")

st.markdown("""

In this project I developed an ML-model for 24-hour
temperature forecasting in Vancover by employing historical
hourly weather observations.

A LightGBM regression model predicts the temperature
change over the next 24 hours using recent temperature
measurements and temporal features.

Model performance is evaluated against a persistence
baseline on a chronologically separated test dataset.
""")


# Load trained model

model_path = (
    Path(__file__).resolve().parent
    / "lightgbm_model_temp_change.pkl"
)

model = joblib.load(model_path)


# Chronological test split

# Prepare data using the final model pipeline

X, y = prepare_data(horizon=24)

X = X[model.feature_name_]

# Chronological test split

_, X_test, _, y_test = split_data(X, y)


# Prediction

change_pred = model.predict(X_test)
y_pred = X_test["t_now"] + change_pred
y_baseline = X_test["t_now"]


# Model evaluation

rmse = mean_squared_error(y_test, y_pred)**0.5
rmse_baseline = mean_squared_error(y_test, y_baseline)**0.5

improvement = (1 - rmse / rmse_baseline) * 100


# Display metrics

col1, col2, col3 = st.columns(3)

col1.metric(
    "Model RMSE",
    f"{rmse:.2f} °C",
    border=True
)

col2.metric(
    "Baseline RMSE",
    f"{rmse_baseline:.2f} °C",
    border=True
)

col3.metric(
    "RMSE Reduction",
    f"{improvement:.1f}%",
    border=True
)

st.divider()


# Prepare results

results = pd.DataFrame({
    "Forecast time": (
        X_test.index + pd.Timedelta(hours=24)
    ).to_numpy(),

    "Actual": y_test.to_numpy() - 273.15,
    "LightGBM": y_pred.to_numpy() - 273.15,
    "Baseline": y_baseline.to_numpy() - 273.15
})

results["Residual"] = (
    results["Actual"] - results["LightGBM"]
)


# Navigation tabs

tab1, tab2, tab3, tab4 = st.tabs([
    "Temperature Forecast",
    "Model Performance",
    "Model Insights",
    "Data & Methodology"
])


# ==================================================
# TAB 1: FORECAST EXPLORER
# ==================================================

with tab1:

    st.subheader("Actual vs. Predicted Temperature")

    st.write("""
    Explore historical 24-hour forecasts and compare
    the LightGBM model with observed temperatures
    and the persistence baseline.
    """)

    # Interactive date selection

    start_date = st.selectbox(
        "Select a starting date",
        options=results["Forecast time"].dt.date.unique()
    )

    start = pd.Timestamp(start_date)
    end = start + pd.Timedelta(days=7)

    selected = results[
        (results["Forecast time"] >= start) &
        (results["Forecast time"] < end)
    ]

    # Interactive plot

    fig = px.line(
        selected,
        x="Forecast time",
        y=["Actual", "LightGBM", "Baseline"],
        labels={
            "value": "Temperature (°C)",
            "variable": "Series"
        },
        color_discrete_map={
            "Actual": "#E2E8F0",
            "LightGBM": "#38BDF8",
            "Baseline": "#F59E0B"
        }
    )

    fig.update_traces(
        line=dict(dash="dash"),
        selector=dict(name="Baseline")
    )

    fig.update_layout(
        font=dict(size=17),
        height=450,
        legend=dict(font=dict(size=16)),
        xaxis=dict(tickfont=dict(size=15)),
        yaxis=dict(tickfont=dict(size=15))
    )

    st.plotly_chart(fig)

    st.caption("""
    Each prediction represents a 24-hour-ahead
    forecast. The selected date displays up to seven
    days of predictions from the test dataset.
    """)


# ==================================================
# TAB 2: ERROR ANALYSIS
# ==================================================

with tab2:

    st.subheader("Prediction Error Analysis")

    st.write("""
    The residual distribution illustrates insight into
    prediction accuracy and potential systematic bias
    across the test dataset.
    """)

    fig_error = px.histogram(
        results,
        x="Residual",
        nbins=50,
        color_discrete_sequence=["#120441"],
        labels={"Residual": "Prediction Error (°C)"}
    )

    fig_error.add_vline(
        x=0,
        line_dash="dash",
        line_color="white"
    )

    fig_error.update_layout(
        font=dict(size=17),
        height=400,
        yaxis_title="Frequency",
        bargap=0.05
    )

    st.plotly_chart(fig_error)

    st.markdown("""
    **How to interpret this chart**

    - Positive residuals indicate that the model
      underestimates the actual temperature.

    - Negative residuals indicate that the model
      overestimates the actual temperature.

    - A mean residual close to zero indicates low
      average prediction bias.

    - A narrower distribution indicates smaller
      prediction errors.
    """)


# ==================================================
# TAB 3: EXPLAINABLE AI
# ==================================================

with tab3:

    st.subheader("Feature Importance")

    st.write("""
    Feature importance is calculated with the total
    gain of each feature across the LightGBM decision
    trees. The values are normalized to percentages
    for simpler comparison.
    """)

    importance = pd.DataFrame({
        "Feature": X.columns,
        "Importance": model.booster_.feature_importance(
            importance_type="gain"
        )
    })

    importance["Importance"] = (
        importance["Importance"] /
        importance["Importance"].sum() * 100
    )

    importance = importance.sort_values(
        "Importance",
        ascending=True
    )

    fig_importance = px.bar(
        importance,
        x="Importance",
        y="Feature",
        orientation="h",
        color_discrete_sequence=["#38BDF8"],
        labels={"Importance": "Relative Gain (%)"}
    )

    fig_importance.update_traces(
        texttemplate="%{x:.1f}%",
        textposition="outside"
    )

    fig_importance.update_layout(
        font=dict(size=17),
        height=400,
        xaxis=dict(
            tickfont=dict(size=15),
            range=[
                0,
                importance["Importance"].max() * 1.20
            ]
        ),
        yaxis=dict(tickfont=dict(size=15))
    )
    
    fig.update_layout(height=750)

    fig.update_yaxes(
        tickmode="linear",
        dtick=1
    )

    st.plotly_chart(fig_importance)
    fig.update_yaxes(tickfont=dict(size=14))

    st.markdown("""
    The current temperature contributes the most to the total gain 
    (17.2%), followed by atmospheric pressure (10.0%). 
    Rolling temperature statistics, such as the 24-hour maximum 
    and standard deviation, also contribute considerably.

    This suggests that the model relies primarily on current 
    weather conditions and recent temperature history, while 
    also capturing seasonal patterns.

    Individual temperature lags contribute less to the total gain, 
    possibly due to overlapping information among correlated 
    temperature features.
    """)

    st.divider()

    st.subheader("Forecast Breakdown")

    st.write("""
    SHAP (SHapley Additive exPlanations) values
    explain how individual features contribute
    to the predicted temperature change for
    a selected forecast.
    """)

    st.caption("""
    Available forecast timestamps correspond to the
    period selected in the Forecast Explorer tab.
    """)

    # Select an individual forecast

    sample_id = st.selectbox(
        "Select forecast timestamp",
        options=selected.index,
        format_func=lambda i: str(
            results.loc[i, "Forecast time"]
        )
    )

    # Select corresponding features

    sample = X_test.iloc[[sample_id]]

    predicted_change = model.predict(sample)[0]

    current_temp = (
        sample["t_now"].iloc[0] - 273.15
    )

    forecast_temp = current_temp + predicted_change

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Current Temperature",
        f"{current_temp:.2f} °C",
        border=True
    )

    col2.metric(
        "Predicted Change",
        f"{predicted_change:+.2f} °C",
        border=True
    )

    col3.metric(
        "24h Forecast",
        f"{forecast_temp:.2f} °C",
        border=True
    )

    # Initialize SHAP explainer

    explainer = shap.TreeExplainer(model)

    # Calculate SHAP values

    shap_values = explainer(sample)

    # Visualize explanation

    shap.plots.waterfall(
        shap_values[0],
        show=False
    )

    fig_shap = plt.gcf()
    fig_shap.set_size_inches(9, 5)

    left, right = st.columns([2, 1])

    with left:

        st.pyplot(fig_shap)

    with right:

        st.markdown("""
        **How to interpret this chart**

        - Red bars increase the predicted
          temperature change.

        - Blue bars decrease the predicted
          temperature change.

        - E[f(X)] represents the reference
          model output.

        - f(x) represents the individual
          predicted temperature change.

        Feature contributions are expressed
        in Kelvin [K].

        SHAP explains the predicted temperature
        change rather than the absolute
        temperature forecast.
        """)

    plt.close(fig_shap)


# ==================================================
# TAB 4: DATA & METHODOLOGY
# ==================================================

with tab4:

    st.subheader("Data and Methodology")

    st.markdown("""
    ### Data

    Historical hourly weather observations from Vancouver
    are used to develop and evaluate the forecasting model.

    The dataset includes temperature, atmospheric pressure,
    humidity, wind speed and wind direction.

    ### Feature Engineering

    The model combines 22 input features representing
    current weather conditions, historical observations,
    rolling temperature statistics, short-term weather
    changes and temporal patterns.
    """)

    feature_description = pd.DataFrame({
        "Feature Group": [
            "Current temperature",
            "Temperature lags",
            "Rolling temperature statistics",
            "Temperature changes",
            "Atmospheric pressure",
            "Humidity",
            "Wind",
            "Temporal features"
        ],
        "Description": [
            "Temperature at the time of prediction",
            "Historical temperature observations",
            "Recent temperature averages, extremes and variability",
            "Short-term temperature fluctuations",
            "Current atmospheric pressure and recent pressure changes",
            "Current humidity conditions",
            "Wind speed and directional information",
            "Daily and seasonal patterns"
        ]
    })

    st.dataframe(
        feature_description,
        hide_index=True,
        use_container_width=True
    )

    st.markdown("""
    ### Model

    A LightGBM regression model is trained to predict
    the temperature change over the next 24 hours.

    Instead of predicting the future temperature directly,
    the model estimates the difference between the current
    and future temperature.

    The predicted change is then added to the current
    temperature to obtain the final forecast.
    """)

    st.latex(
        r"\hat{T}_{t+24} = T_t + \widehat{\Delta T}_{24h}"
    )

    st.markdown("""
    ### Validation

    The dataset is split chronologically into
    80% training and 20% testing data.

    The final 24 training samples are excluded
    to prevent target leakage across the split.

    Model performance is evaluated on unseen
    observations from the held-out test period.

    ### Baselines

    The LightGBM model is evaluated against simple
    baseline forecasting methods to determine whether
    it provides an improvement over conventional approaches.

    The persistence baseline assumes that the temperature
    remains unchanged over the next 24 hours.
    """)

    st.latex(r"\hat{T}_{t+24} = T_t")

    st.markdown("""
    ### Evaluation

    Model performance is measured using Root
    Mean Squared Error (RMSE).

    RMSE measures the difference between predicted
    and observed temperatures, with larger prediction
    errors receiving greater weight.

    Lower RMSE values indicate better predictive performance.
    """)

    st.latex(
        r"RMSE = \sqrt{\frac{1}{n}"
        r"\sum_{i=1}^{n}(y_i-\hat{y}_i)^2}"
    )

    st.divider()

    st.subheader("Model Limitations")

    st.markdown("""
    - The model is trained on historical weather observations
      from Vancouver and may not generalize to other locations.

    - Future meteorological observations are not available
      at the time of prediction.

    - Sudden and extreme temperature changes may be
      difficult to predict.

    - Correlated features can affect the interpretation
      of feature importance.

    - Feature importance and SHAP describe model
      behavior rather than causal relationships.

    - This dashboard demonstrates historical forecasts
      rather than live weather predictions.
    """)
import pandas as pd
import numpy as np
import subprocess
import warnings
import joblib
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from sklearn.metrics import mean_squared_error

from model_selection import tune_sarima
from prophet_model import run_prophet
from anomaly_detection import detect_anomalies
from inventory_simulation import simulate_inventory

warnings.filterwarnings("ignore")

print("Step 1: Generating Data...")
subprocess.run(["python", "src/data_generation.py"])

print("Step 2: Preprocessing...")
subprocess.run(["python", "src/preprocessing.py"])

print("Step 3: Loading Data...")

df = pd.read_csv("data/processed/processed_sales_data.csv")
df["date"] = pd.to_datetime(df["date"])

store_product_pairs = df[["store_id", "product_id"]].drop_duplicates()

all_forecasts = []
model_summary = []

print("Step 4: Running Multi-Model Forecasting...")

for _, row in store_product_pairs.iterrows():

    store = row["store_id"]
    product = row["product_id"]

    subset = df[(df["store_id"] == store) &
                (df["product_id"] == product)].copy()

    subset = subset.sort_values("date")
    subset.set_index("date", inplace=True)

    train = subset.iloc[:-90]
    test = subset.iloc[-90:]

    # -------------------
    # Holt-Winters
    # -------------------
    hw_model = ExponentialSmoothing(
        train["sales"],
        trend="add",
        seasonal="add",
        seasonal_periods=12
    ).fit()

    hw_forecast = hw_model.forecast(90)
    hw_rmse = np.sqrt(
        mean_squared_error(test["sales"], hw_forecast)
    )

    # -------------------
    # SARIMA
    # -------------------
    sarima_model, sarima_params, sarima_rmse = tune_sarima(
        train["sales"], test["sales"]
    )

    sarima_forecast = sarima_model.forecast(90)


    # -------------------
    # Prophet
    # -------------------
    (
        prophet_model,
        prophet_forecast,
        prophet_rmse,
        prophet_lower,
        prophet_upper
    ) = run_prophet(
        train["sales"], test["sales"]
    )

    # -------------------
    # Model Selection
    # -------------------
    rmse_dict = {
        "Holt-Winters": hw_rmse,
        "SARIMA": sarima_rmse,
        "Prophet": prophet_rmse
    }

    best_model_name = min(rmse_dict, key=rmse_dict.get)
    best_rmse = rmse_dict[best_model_name]

    # Save Best Model
    model_filename = f"models/store_{store}_product_{product}_{best_model_name}.pkl"

    if best_model_name == "Holt-Winters":
        joblib.dump(hw_model, model_filename)

    elif best_model_name == "SARIMA":
        joblib.dump(sarima_model, model_filename)

    elif best_model_name == "Prophet":
        joblib.dump(prophet_model, model_filename)


    if best_model_name == "Prophet":
        final_forecast = prophet_forecast
        lower = prophet_lower
        upper = prophet_upper
    elif best_model_name == "SARIMA":
        final_forecast = sarima_forecast.values
        lower = final_forecast * 0.95
        upper = final_forecast * 1.05
    else:
        final_forecast = hw_forecast.values
        lower = final_forecast * 0.95
        upper = final_forecast * 1.05

    results = pd.DataFrame({
        "date": test.index,
        "store_id": store,
        "product_id": product,
        "actual": test["sales"].values,
        "forecast": final_forecast,
        "lower_ci": lower,
        "upper_ci": upper
    })

    # -------------------
    # Anomaly Detection
    # -------------------
    results = detect_anomalies(results)

    all_forecasts.append(results)

    model_summary.append({
        "store_id": store,
        "product_id": product,
        "best_model": best_model_name,
        "rmse": best_rmse,
        "holt_winters_rmse": hw_rmse,
        "sarima_rmse": sarima_rmse,
        "prophet_rmse": prophet_rmse
    })

# -----------------------
# Combine Results
# -----------------------
final_forecast_df = pd.concat(all_forecasts)
final_forecast_df.reset_index(drop=True, inplace=True)

# -----------------------
# Inventory Simulation
# -----------------------
inventory_df, total_gap = simulate_inventory(final_forecast_df)

# -----------------------
# Save Outputs
# -----------------------
final_forecast_df.to_csv(
    "outputs/dashboard_ready_data.csv",
    index=False
)

inventory_df.to_csv(
    "outputs/inventory_simulation.csv",
    index=False
)

pd.DataFrame(model_summary).to_csv(
    "outputs/model_summary.csv",
    index=False
)

print("\n🎯 Enterprise Multi-Model Forecasting Pipeline Completed Successfully.")
print("📁 Models saved in 'models/' folder.")
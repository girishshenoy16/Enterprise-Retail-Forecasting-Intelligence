import pandas as pd
import numpy as np
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_squared_error
import warnings

warnings.filterwarnings("ignore")

# Load data
df = pd.read_csv("data/processed_sales_data.csv")
df["date"] = pd.to_datetime(df["date"])

# Select one store-product pair (realistic scenario)
df = df[(df["store_id"] == 1) & (df["product_id"] == 101)]
df = df.sort_values("date")
df.set_index("date", inplace=True)

train = df.iloc[:-90]
test = df.iloc[-90:]

# ------------------------
# Model 1: Holt-Winters
# ------------------------
hw_model = ExponentialSmoothing(
    train["sales"],
    trend="add",
    seasonal="add",
    seasonal_periods=365
).fit()

hw_forecast = hw_model.forecast(90)
hw_rmse = np.sqrt(mean_squared_error(test["sales"], hw_forecast))

# ------------------------
# Model 2: ARIMA
# ------------------------
arima_model = ARIMA(train["sales"], order=(2,1,2)).fit()
arima_forecast = arima_model.forecast(90)
arima_rmse = np.sqrt(mean_squared_error(test["sales"], arima_forecast))

# ------------------------
# Model Selection
# ------------------------
if hw_rmse < arima_rmse:
    best_model = "Holt-Winters"
    final_forecast = hw_forecast
    best_rmse = hw_rmse
else:
    best_model = "ARIMA"
    final_forecast = arima_forecast
    best_rmse = arima_rmse

# Save results
results = pd.DataFrame({
    "actual": test["sales"],
    "forecast": final_forecast
})

results.reset_index(inplace=True)
results.rename(columns={"index":"date"}, inplace=True)

results.to_csv("outputs/dashboard_ready_data.csv", index=False)

# Save metrics
with open("outputs/model_comparison.txt", "w") as f:
    f.write(f"Holt-Winters RMSE: {hw_rmse}\n")
    f.write(f"ARIMA RMSE: {arima_rmse}\n")
    f.write(f"Best Model Selected: {best_model}\n")
    f.write(f"Best RMSE: {best_rmse}\n")

print("Model comparison completed.")
print(f"Best Model: {best_model}")
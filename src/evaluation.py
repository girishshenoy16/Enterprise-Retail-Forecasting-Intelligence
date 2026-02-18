import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np

results = pd.read_csv("outputs/forecast_results.csv")

mae = mean_absolute_error(results["actual"], results["forecast"])
rmse = np.sqrt(mean_squared_error(results["actual"], results["forecast"]))

with open("outputs/metrics.txt", "w") as f:
    f.write(f"MAE: {mae}\n")
    f.write(f"RMSE: {rmse}\n")

print("Evaluation metrics saved.")
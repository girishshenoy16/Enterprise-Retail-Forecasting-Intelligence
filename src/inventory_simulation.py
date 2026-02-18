import pandas as pd

def simulate_inventory(forecast_df, safety_stock=50):

    forecast_df["recommended_stock"] = forecast_df["forecast"] + safety_stock
    forecast_df["stock_gap"] = forecast_df["recommended_stock"] - forecast_df["actual"]

    total_gap = forecast_df["stock_gap"].sum()

    return forecast_df, total_gap
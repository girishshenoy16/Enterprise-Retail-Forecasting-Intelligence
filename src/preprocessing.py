import pandas as pd

df = pd.read_csv("data/raw/raw_sales_data.csv")
df["date"] = pd.to_datetime(df["date"])

df["weekday"] = df["date"].dt.weekday
df["month"] = df["date"].dt.month

df.to_csv("data/processed/processed_sales_data.csv", index=False)
print("Feature engineering completed.")
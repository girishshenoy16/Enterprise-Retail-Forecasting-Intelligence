import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("data/processed/processed_sales_data.csv")
df["date"] = pd.to_datetime(df["date"])

plt.figure()
plt.plot(df["date"], df["sales"])
plt.title("Historical Sales Trend")
plt.xlabel("Date")
plt.ylabel("Sales")
plt.savefig("outputs/historical_trend.png")
print("EDA plot saved.")
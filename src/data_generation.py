import pandas as pd
import numpy as np

np.random.seed(42)

dates = pd.date_range(start="2022-01-01", end="2024-12-31", freq="D")
stores = [1, 2, 3]
products = [101, 102]

data = []

for store in stores:
    for product in products:
        trend = np.linspace(50, 200, len(dates))
        seasonality = 40 * np.sin(np.arange(len(dates)) * (2 * np.pi / 365))
        noise = np.random.normal(0, 10, len(dates))
        promotion = np.random.choice([0, 1], len(dates), p=[0.8, 0.2])

        sales = trend + seasonality + noise + (promotion * 20)

        for i in range(len(dates)):
            data.append([
                dates[i],
                store,
                product,
                round(sales[i], 2),
                promotion[i]
            ])

df = pd.DataFrame(data, columns=[
    "date", "store_id", "product_id", "sales", "promotion"
])

df.to_csv("data/raw/raw_sales_data.csv", index=False)
print("Multi-store synthetic data generated.")
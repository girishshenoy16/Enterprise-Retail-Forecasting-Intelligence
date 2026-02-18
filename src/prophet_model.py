from prophet import Prophet
import pandas as pd
import numpy as np
from sklearn.metrics import mean_squared_error

def run_prophet(train_series, test_series):

    df = train_series.reset_index()
    df.columns = ["ds","y"]

    model = Prophet(daily_seasonality=True)
    model.fit(df)

    future = model.make_future_dataframe(periods=len(test_series))
    forecast = model.predict(future)

    forecast_slice = forecast.tail(len(test_series))

    yhat = forecast_slice["yhat"].values
    yhat_lower = forecast_slice["yhat_lower"].values
    yhat_upper = forecast_slice["yhat_upper"].values

    rmse = np.sqrt(mean_squared_error(test_series.values, yhat))

    return model, yhat, rmse, yhat_lower, yhat_upper
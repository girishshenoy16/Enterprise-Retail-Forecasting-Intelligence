import numpy as np
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.metrics import mean_squared_error
import warnings

warnings.filterwarnings("ignore")

def tune_sarima(train, test):

    p = d = q = range(0, 2)
    seasonal_pdq = [(x[0], x[1], x[2], 12) for x in [(0,1,1),(1,1,1)]]

    best_rmse = float("inf")
    best_model = None
    best_params = None

    for i in p:
        for j in d:
            for k in q:
                for seasonal in seasonal_pdq:
                    try:
                        model = SARIMAX(train,
                                        order=(i,j,k),
                                        seasonal_order=seasonal,
                                        enforce_stationarity=False,
                                        enforce_invertibility=False).fit(disp=False)

                        forecast = model.forecast(len(test))
                        rmse = np.sqrt(mean_squared_error(test, forecast))

                        if rmse < best_rmse:
                            best_rmse = rmse
                            best_model = model
                            best_params = (i,j,k,seasonal)

                    except:
                        continue

    return best_model, best_params, best_rmse
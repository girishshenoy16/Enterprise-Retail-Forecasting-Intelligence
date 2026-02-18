import numpy as np
from sklearn.metrics import mean_squared_error

def walk_forward_validation(model_class, data, train_size=365, step=30):

    rmse_scores = []
    start = 0

    while start + train_size + step < len(data):

        train = data[start:start+train_size]
        test = data[start+train_size:start+train_size+step]

        model = model_class(train).fit()
        forecast = model.forecast(step)

        rmse = np.sqrt(mean_squared_error(test, forecast))
        rmse_scores.append(rmse)

        start += step

    return np.mean(rmse_scores)
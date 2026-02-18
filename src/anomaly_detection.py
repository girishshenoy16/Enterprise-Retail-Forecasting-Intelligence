import numpy as np

def detect_anomalies(df):

    mean = df["actual"].mean()
    std = df["actual"].std()

    df["anomaly"] = np.where(
        abs(df["actual"] - mean) > 2 * std,
        1,
        0
    )

    return df
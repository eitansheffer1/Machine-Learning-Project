"""
Feature definitions shared by model_training.ipynb and predict.py.

Everything the saved model needs at prediction time lives here, so that
joblib can load models/model.joblib in a fresh environment.
"""

import numpy as np
import pandas as pd

from sensing import build_features

# Each prediction uses only the same day's data (history features were tested and did not help)
LOOKBACK_DAYS = 0

CATEGORICAL = ["location", "weather_code", "wind_dir_sector", "season"]
NUMERIC = [
    "temperature_2m_max", "temperature_2m_min", "temperature_2m_mean",
    "precipitation_sum", "precipitation_hours", "precip_intensity",
    "wind_speed_10m_max", "wind_speed_level", "relative_humidity_2m_mean", "pressure_msl_mean",
]
WIND_DIR = ["wind_direction_10m_dominant"]
FEATURES = CATEGORICAL + NUMERIC + WIND_DIR


# Wind direction on the unit circle. Named functions, not lambdas, so the pipeline can be pickled.
def deg_to_sin(x):
    return np.sin(np.deg2rad(x))


def deg_to_cos(x):
    return np.cos(np.deg2rad(x))


def wind_sin_name(transformer, input_features):
    return ["wind_sin"]


def wind_cos_name(transformer, input_features):
    return ["wind_cos"]


def build_climatology(final_df: pd.DataFrame, window_days: int = 7) -> pd.DataFrame:
    """
    Fallback for days without any data: for every city and day of the year, the share of
    days within +-window_days (over all years) that were followed by rain, and the
    resulting majority prediction. Computed from the training data only.
    """
    d = final_df[["location", "date", "RainTomorrow"]].copy()
    d["doy"] = pd.to_datetime(d["date"]).dt.dayofyear.clip(upper=365)
    rows = []
    for loc, g in d.groupby("location"):
        for doy in range(1, 366):
            dist = np.abs(g["doy"] - doy)
            near = np.minimum(dist, 365 - dist) <= window_days
            rate = g.loc[near, "RainTomorrow"].mean()
            rows.append({"location": loc, "doy": doy, "rain_rate": rate, "prediction": int(rate > 0.5)})
    return pd.DataFrame(rows)


def make_features(sensed: pd.DataFrame) -> pd.DataFrame:
    """
    Turn sensed raw data (location, date and the daily API variables) into model inputs.
    Applies the same build_features() used for final_dataset.csv. Missing values stay NaN,
    the model pipeline imputes them.
    """
    df = build_features(sensed)
    df["date"] = pd.to_datetime(df["date"])
    for col in FEATURES:
        if col not in df.columns:
            df[col] = np.nan
        if col != "location":
            # nullable Int64 codes and None become plain floats with NaN, which scikit-learn accepts
            df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)
    return df

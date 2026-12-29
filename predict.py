"""
Group 24, Part B: predict RainTomorrow for a date range.

    python predict.py --start YYYY-MM-DD --end YYYY-MM-DD --out predictions.csv

For every location and every day in [start, end] (both included) it writes one row
id,prediction where id is <location>_<YYYY-MM-DD> (local date, timezone=auto) and
prediction is 1 if at least 1.0 mm of precipitation is predicted for the next day.

Steps: download the raw data into test/ (never after end_date), sense, build features,
and classify with the saved model models/model.joblib. No retraining.

A row is written for every location and day, also when the API returned nothing:
1. A value missing on a day is taken from the same city's previous day, up to
   MAX_CARRY_DAYS back. For this the download starts MAX_CARRY_DAYS before start_date.
2. A value still missing is filled inside the model pipeline with the training median.
3. A day with no data at all, even after step 1, gets the climatology prediction:
   the majority RainTomorrow of the same city around the same date in 2006-2025.
"""

import argparse
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from data_collection import LOCATIONS, collect
from features import FEATURES, LOOKBACK_DAYS, make_features
from sensing import DAILY_VARIABLES, sense

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "model.joblib"
CLIMATOLOGY_PATH = BASE_DIR / "models" / "climatology.csv"
TEST_DIR = BASE_DIR / "test"
MAX_CARRY_DAYS = 3  # how far back a missing value may be taken from
LAST_RESORT_PREDICTION = 0  # only if the climatology file itself is missing


def climatology_prediction(rows: pd.DataFrame) -> np.ndarray:
    """Majority RainTomorrow of the same city around the same day of the year."""
    if not CLIMATOLOGY_PATH.exists():
        return np.full(len(rows), LAST_RESORT_PREDICTION, dtype=int)
    clim = pd.read_csv(CLIMATOLOGY_PATH)
    key = rows[["location"]].assign(doy=rows["date"].dt.dayofyear.clip(upper=365))
    pred = key.merge(clim, on=["location", "doy"], how="left")["prediction"]
    return pred.fillna(LAST_RESORT_PREDICTION).astype(int).to_numpy().copy()


def predict(start_date: str, end_date: str, out_csv: str = "predictions.csv") -> pd.DataFrame:
    start = pd.Timestamp(start_date)
    end = pd.Timestamp(end_date)
    if end < start:
        raise ValueError(f"end date {end_date} is before start date {start_date}")

    # 1. Download raw data into test/, starting a few days early for the fallback. Never after end_date.
    fetch_start = start - pd.Timedelta(days=max(LOOKBACK_DAYS, MAX_CARRY_DAYS))
    try:
        collect(fetch_start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d"), TEST_DIR)
    except Exception as exc:  # a failed download must not stop the predictions file
        logging.error("Data collection failed (%s). Predicting with the data that did arrive.", exc)

    # 2. Sensing onto a full grid of every location and day, then carry values forward
    full = pd.MultiIndex.from_product(
        [list(LOCATIONS), pd.date_range(fetch_start, end, freq="D")], names=["location", "date"]
    ).to_frame(index=False)
    sensed = sense(TEST_DIR, list(LOCATIONS))
    if not sensed.empty:
        sensed["date"] = pd.to_datetime(sensed["date"])
        full = full.merge(sensed, on=["location", "date"], how="left")
    for col in DAILY_VARIABLES:
        if col not in full.columns:
            full[col] = np.nan
    had_data = full[DAILY_VARIABLES].notna().any(axis=1)
    full[DAILY_VARIABLES] = full.groupby("location")[DAILY_VARIABLES].ffill(limit=MAX_CARRY_DAYS)
    # judged on the API variables only: season and other derived columns exist for every date
    usable = full[DAILY_VARIABLES].notna().any(axis=1)

    # 3. Features, only for the requested range
    rows = make_features(full)
    rows = rows[(rows["date"] >= start) & (rows["date"] <= end)].reset_index(drop=True)
    in_range = ((full["date"] >= start) & (full["date"] <= end)).to_numpy()
    had_data = had_data.to_numpy()[in_range]
    usable = usable.to_numpy()[in_range]

    # 4. Classify. Days with no data at all, even after carrying forward, use climatology.
    prediction = climatology_prediction(rows)
    if usable.any():
        model = joblib.load(MODEL_PATH)
        prediction[usable] = model.predict(rows.loc[usable, FEATURES]).astype(int)

    carried = usable & ~had_data
    if carried.any():
        logging.warning("%d rows had no data and used the previous days' values.", int(carried.sum()))
    if (~usable).any():
        logging.warning("%d rows had no data within %d days and used the climatology prediction.",
                        int((~usable).sum()), MAX_CARRY_DAYS)

    # 5. Output
    out = pd.DataFrame({
        "id": rows["location"] + "_" + rows["date"].dt.strftime("%Y-%m-%d"),
        "prediction": prediction,
    })
    out.to_csv(out_csv, index=False)
    logging.info("Wrote %d predictions to %s", len(out), out_csv)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict RainTomorrow for a date range.")
    parser.add_argument("--start", required=True, help="first date, YYYY-MM-DD")
    parser.add_argument("--end", required=True, help="last date, YYYY-MM-DD (included)")
    parser.add_argument("--out", default="predictions.csv", help="output CSV path")
    args = parser.parse_args()
    predict(args.start, args.end, args.out)

Group: 24

# 🌦️ Machine Learning Project (364-1-1811) — Part A: Data Collection, Understanding & Preparation

Binary classification pipeline predicting **`RainTomorrow`** (`1` if next day's `precipitation_sum >= 1.0` mm, else `0`) across 6 global cities (`london`, `berlin`, `new_york`, `tokyo`, `sydney`, `vancouver`) using 20 full calendar years (`2006-01-01` to `2025-12-31`) from the **Open-Meteo Historical Weather API** (`ERA5` reanalysis up to 2016, ECMWF IFS from 2017).

**Python version:** 3.11 (the grading environment). All package versions in `requirements.txt` are pinned and were tested on Python 3.11.

**Part B run command:** `python predict.py --start YYYY-MM-DD --end YYYY-MM-DD --out predictions.csv` (details in the Part B section below).

---

## 📁 Repository Structure

```text
├── data/
│   ├── raw/
│   │   ├── london.json, berlin.json, new_york.json, tokyo.json, sydney.json, vancouver.json
│   │   └── sensed_data.csv          # Unified deduplicated raw table (43,830 rows, 14 columns)
│   └── processed/
│       └── final_dataset.csv        # Final prepared dataset (43,824 rows, 17 columns)
├── figures/                         # All High-DPI figures for the Notebook & Report
├── data_collection.py               # Task 1.1: Open-Meteo API client with rate-limiting & retry backoff
├── sensing.py                       # Tasks 1.2-1.3 & Section 4: Offline JSON -> CSV sensing & preparation
├── dataset_creation.ipynb           # Section 3 & 4: Full EDA, Sanity Checks, Discretization & Engineering
└── requirements.txt                 # Required Python packages
```

---

## 🚀 How to Run the Pipeline

1. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
2. **Collect raw weather data (`data/raw/*.json`)**:
   ```bash
   python data_collection.py
   ```
   *(Uses local JSON cache if files already exist in `data/raw/` for the same dates and variables; pass `--force-refresh` to re-download from Open-Meteo. Optional `--start YYYY-MM-DD --end YYYY-MM-DD --out-dir <folder>` download another range into another folder.)*
3. **Run offline sensing and data preparation (`sensed_data.csv` & `final_dataset.csv`)**:
   ```bash
   python sensing.py
   ```
4. **Explore full analysis, visualizations, and report context**:
   Open `dataset_creation.ipynb` in Jupyter Notebook / VS Code / GitHub.

---

## 🧩 File Roles

| File | Role |
|---|---|
| `data_collection.py` | One GET request per city for the full 2006–2025 range with `timezone=auto`. Counts requests and waits before exceeding 5,000 per hour or 10,000 per 24 hours (retries are counted too). Retries HTTP 429 and 5xx with exponential backoff, stops immediately on HTTP 400. Saves each response body to `data/raw/<city>.json` exactly as received and skips cities whose cached file already covers the same dates and variables. |
| `sensing.py` | Offline only, makes no API calls. Reads the six raw JSON files, adds `location` and `date`, removes duplicates on `location + date`, saves `sensed_data.csv`, creates `RainTomorrow` from the next day's `precipitation_sum >= 1.0` within each city, drops each city's last day, applies `build_features()` and saves `final_dataset.csv`. |
| `sensing.build_features()` | The Section 4 preparation in one stateless, row-wise function with fixed thresholds. It needs no target and no other rows, so Part B will call it unchanged on raw test samples. |
| `dataset_creation.ipynb` | All Section 3 and 4 analyses with saved outputs, including the hypothesis tests, data quality checks and the Part B robustness check. It reuses `build_features()` from `sensing.py`. Run it from the project root. |

## ⚠️ Note on the Two Added Variables

`relative_humidity_2m_mean` and `pressure_msl_mean` are collected in addition to the 10 mandatory variables. If the Part B test JSON contains only the mandatory variables, a fallback model trained without these two columns can be used, and the notebook (Section 4.4) measures its cost.

---

# 🤖 Part B: Model Training, Comparison & Final Predictions

**Group:** 24
**Python version:** 3.11. The model was trained and `predict.py` was tested on Python 3.11 in a clean environment installed from `requirements.txt` (exact pinned versions).

## 🚀 How to Run the Predictions

Run from the project root, where `predict.py`, `requirements.txt` and `README.md` are located.

1. **Create a clean Python 3.11 environment and install the pinned packages**:
   ```bash
   py -3.11 -m venv .venv          # Linux / macOS: python3.11 -m venv .venv
   .venv\Scripts\activate          # Linux / macOS: source .venv/bin/activate
   pip install -r requirements.txt
   ```
2. **Run the prediction for a date range (both ends included)**:
   ```bash
   python predict.py --start YYYY-MM-DD --end YYYY-MM-DD --out predictions.csv
   ```
   Example: `python predict.py --start 2026-11-25 --end 2026-12-01 --out predictions.csv`

The same can be called from Python: `from predict import predict; predict(start_date, end_date, out_csv)`.

### What `predict.py` does

1. Downloads the raw data of the six locations from the Open-Meteo API into a folder named `test/` (via `data_collection.collect`, `timezone=auto`). It starts 3 days before `start_date` for the missing-value fallback below and never requests anything after `end_date`.
2. Runs sensing (`sensing.sense`) and feature building (`features.make_features`), the same steps used for training.
3. Classifies with the saved model `models/model.joblib`. **No retraining** is done.
4. Writes a CSV with the header `id,prediction`, one row per location and day. `id` is `<location>_<YYYY-MM-DD>` (local date), for example `new_york_2026-12-03`, and `prediction` is `0` or `1` (RainTomorrow).

A row is written for every location and day even if the API returned no data:
1. A missing value is taken from the same city's previous day, up to 3 days back.
2. A value that is still missing is filled inside the model pipeline with the training median.
3. A day with no data at all gets the climatology prediction from `models/climatology.csv`, the majority `RainTomorrow` of the same city around the same date in 2006-2025.

## 🧠 Chosen Model

A neural network (`MLPClassifier`) with hidden layers (64, 32), `alpha=0.1`, `relu` activation, `learning_rate_init=0.001`, `batch_size=200`, with one-hot encoding, median imputation, standard scaling and sin/cos encoding of wind direction inside one scikit-learn pipeline. Validation (2022-2025): Accuracy 72.0%, F1 0.54, ROC-AUC 0.773. The saved model was refit on all the data, 2006-01-01 to 2025-12-30, which ends before 24.11.2026 as required.

## 📁 Part B Files

```text
├── predict.py                       # Prediction entry point: predict(start_date, end_date, out_csv) + CLI
├── features.py                      # Feature list and make_features(), shared by training and predict.py
├── model_training.ipynb             # Part B notebook with outputs: split, Decision Tree, MLP, K-Means, Naive Bayes, comparison, chosen model
├── models/
│   ├── model.joblib                 # Chosen model: full preprocessing + MLP pipeline
│   └── climatology.csv              # Fallback prediction per city and day of year
├── data/processed/
│   ├── final_dataset.csv            # Dataset used for training and validation
│   └── split_assignment.csv         # Train / gap / validation assignment of every row
└── figures/partB_*.png              # Figures of the Part B notebook and report
```

`data_collection.py` and `sensing.py` from Part A are reused by `predict.py` (`sense()` was added to `sensing.py` for reading the `test/` folder).

To rerun the notebook, open `model_training.ipynb` from the project root with the same Python 3.11 environment. A full run takes about 15 minutes.

## ⚠️ Notes

- The test outputs (`test/`, `predictions.csv`) and the virtual environment (`.venv/`) are not part of the submission and are listed in `.gitignore`.
- The Part A note on the two added variables no longer applies: `predict.py` downloads `relative_humidity_2m_mean` and `pressure_msl_mean` together with the 10 mandatory variables, so no separate fallback model is needed. If they are missing for a day, the fallback steps above are used.


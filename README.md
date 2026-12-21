Group: 24

# 🌦️ Machine Learning Project (364-1-1811) — Part A: Data Collection, Understanding & Preparation

Binary classification pipeline predicting **`RainTomorrow`** (`1` if next day's `precipitation_sum >= 1.0` mm, else `0`) across 6 global cities (`london`, `berlin`, `new_york`, `tokyo`, `sydney`, `vancouver`) using 20 full calendar years (`2006-01-01` to `2025-12-31`) from the **Open-Meteo Historical Weather API** (`ERA5` reanalysis up to 2016, ECMWF IFS from 2017).

**Python version:** 3.11 (the grading environment). All package versions in `requirements.txt` are pinned and were tested on Python 3.11.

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

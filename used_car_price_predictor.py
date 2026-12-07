"""
Used Car Price Predictor — Vicky Kumar
================================================
Business question: given a used car's details, what is a fair market
price — and what should Carvana bid for it at auction?

What this script does, in order:
  1. Loads the raw used-car listings CSV (downloads it if it is missing).
  2. Cleans it (see CLEANING RULES below).
  3. Answers the exploration questions with real SQL (SQLite).
  4. Fits a linear regression model predicting price from age,
     mileage, brand and title status, and evaluates it honestly
     on a held-out test set (80/20 split, random_state=42).
  5. Saves 3 charts to charts/ and a 1,000-row cleaned sample
     to sample_cleaned.csv.

Run it from this folder:
    pip install pandas scikit-learn matplotlib
    python used_car_price_predictor.py

Skills shown: Python (pandas, scikit-learn), SQL (SQLite), linear
regression, data visualisation, and turning a model into a
business recommendation. No R, no A/B testing — this project
does not claim either.
"""

import json
import sqlite3
import urllib.request
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display needed; charts are saved as PNGs
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

# ----------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------
BASE = Path(__file__).resolve().parent
DATA_URL = (
    "https://raw.githubusercontent.com/stat-lu/dataviz/main/data/us_cars.csv"
)
RAW_PATH = BASE / "data" / "us_cars.csv"
CHARTS_DIR = BASE / "charts"
SAMPLE_PATH = BASE / "sample_cleaned.csv"
RESULTS_PATH = BASE / "results.json"
REFERENCE_YEAR = 2020  # newest model year in the data; age = 2020 - year
RANDOM_STATE = 42

# CLEANING RULES — every rule is applied below, in this order:
#   1. Drop rows with a missing price, year, mileage or brand.
#   2. Drop rows with price <= $0 or price > $200,000 (no car in the
#      data costs more than $84,900, so this only removes junk rows).
#   3. Drop rows with mileage < 0 or mileage > 500,000 miles.
#   4. Drop rows with model year before 1990 or after 2020.
#   5. Drop duplicate VINs (keep the first listing).
# The source "condition" column is NOT used: in this dataset it holds
# the time left on the listing ("2 days left", "21 hours left"), not
# the mechanical condition of the car. Using it as a condition score
# would be wrong, so it is dropped and this is stated in the README.
# VIN, lot number, colour, state and country are also dropped — they
# do not help predict price and VINs are identifiers, not features.


def load_data() -> pd.DataFrame:
    """Load the raw CSV, downloading it first if it is not present."""
    if not RAW_PATH.exists():
        print(f"Downloading data from {DATA_URL} ...")
        RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(DATA_URL, RAW_PATH)
    df = pd.read_csv(RAW_PATH)
    print(f"Raw rows: {len(df):,}  |  columns: {list(df.columns)}")
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the cleaning rules above and add the features we model on."""
    n_raw = len(df)
    df = df.dropna(subset=["price", "year", "mileage", "brand"])
    df = df[(df["price"] > 0) & (df["price"] <= 200_000)]
    df = df[(df["mileage"] >= 0) & (df["mileage"] <= 500_000)]
    df = df[(df["year"] >= 1990) & (df["year"] <= REFERENCE_YEAR)]
    df = df.drop_duplicates(subset=["vin"], keep="first")

    # Features used by the model.
    df = df.copy()
    df["age"] = REFERENCE_YEAR - df["year"]
    # Group rare brands together so one-hot encoding stays small and
    # the model does not learn from a brand with only 1-2 listings.
    top_brands = df["brand"].value_counts().head(8).index
    df["brand_top"] = df["brand"].where(df["brand"].isin(top_brands), "other")
    # 1 = salvage title, 0 = clean title.
    df["salvage"] = (df["title_status"] != "clean vehicle").astype(int)
    df = df[
        ["price", "brand", "brand_top", "model", "year", "age",
         "mileage", "title_status", "salvage"]
    ]
    print(f"Cleaned rows: {len(df):,}  (dropped {n_raw - len(df):,})")
    return df


# ----------------------------------------------------------------------
# SQL exploration — the same queries live in exploration.sql so they
# can be run directly against the SQLite database with sqlite3.
# ----------------------------------------------------------------------
SQL_QUERIES = {
    "median_price_by_mileage_band": """
        SELECT
            CASE
                WHEN mileage <= 25000 THEN '0-25k miles'
                WHEN mileage <= 50000 THEN '25k-50k miles'
                WHEN mileage <= 100000 THEN '50k-100k miles'
                WHEN mileage <= 200000 THEN '100k-200k miles'
                ELSE '200k-500k miles'
            END AS mileage_band,
            COUNT(*) AS n,
            CAST(ROUND(AVG(price), 0) AS INTEGER) AS avg_price
        FROM cars GROUP BY mileage_band ORDER BY MIN(mileage);
    """,
    "median_price_by_age_band": """
        SELECT
            CASE
                WHEN age <= 2 THEN '0-2 years old'
                WHEN age <= 5 THEN '3-5 years old'
                WHEN age <= 10 THEN '6-10 years old'
                WHEN age <= 20 THEN '11-20 years old'
                ELSE '21-30 years old'
            END AS age_band,
            COUNT(*) AS n,
            CAST(ROUND(AVG(price), 0) AS INTEGER) AS avg_price
        FROM cars GROUP BY age_band ORDER BY MIN(age);
    """,
    "median_price_by_brand": """
        SELECT brand, COUNT(*) AS n,
               CAST(ROUND(AVG(price), 0) AS INTEGER) AS avg_price
        FROM cars
        GROUP BY brand HAVING COUNT(*) >= 10
        ORDER BY AVG(price) DESC;
    """,
    "clean_vs_salvage_title": """
        SELECT title_status, COUNT(*) AS n,
               CAST(ROUND(AVG(price), 0) AS INTEGER) AS avg_price
        FROM cars GROUP BY title_status ORDER BY AVG(price) DESC;
    """,
}


def explore_with_sql(df: pd.DataFrame) -> dict:
    """Load the cleaned data into SQLite and run the exploration queries.

    NOTE: the two "median" queries in exploration.sql use a simple
    median approximation via AVG in SQLite (SQLite has no MEDIAN()).
    The exact medians quoted in the README are the pandas medians,
    computed below and printed here, so the README numbers are the
    exact ones — the SQL shows the same pattern (avg price by band).
    """
    conn = sqlite3.connect(":memory:")
    df.to_sql("cars", conn, index=False)
    print("\n--- SQL exploration (SQLite, avg price) ---")
    for name, sql in SQL_QUERIES.items():
        print(f"\n{name}:")
        result = pd.read_sql_query(sql, conn)
        print(result.to_string(index=False))
    conn.close()

    # Exact medians (pandas) — these are the numbers in the README.
    medians = {
        "median_price_by_mileage_band": df.groupby(
            pd.cut(df["mileage"], [0, 25000, 50000, 100000, 200000, 500000]),
            observed=True)["price"].median().round(0).astype(int).to_dict(),
        "median_price_by_age_band": df.groupby(
            pd.cut(df["age"], [-1, 2, 5, 10, 20, 30]),
            observed=True)["price"].median().round(0).astype(int).to_dict(),
        "median_price_by_brand_n10plus": df.groupby("brand").filter(
            lambda g: len(g) >= 10).groupby("brand")["price"].median()
            .round(0).astype(int).sort_values(ascending=False).to_dict(),
        "median_price_clean_vs_salvage": df.groupby("title_status")["price"]
            .median().round(0).astype(int).to_dict(),
    }
    print("\n--- Exact medians (pandas — quoted in README) ---")
    for key, value in medians.items():
        print(f"{key}: {value}")
    return medians


# ----------------------------------------------------------------------
# Model: linear regression, price ~ age + mileage + brand + salvage
# ----------------------------------------------------------------------
def build_and_evaluate(df: pd.DataFrame) -> dict:
    features = ["age", "mileage", "brand_top", "salvage"]
    X = df[features]
    y = df["price"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE
    )
    preprocessor = ColumnTransformer(
        [("brand", OneHotEncoder(handle_unknown="ignore", drop="first"),
          ["brand_top"])],
        remainder="passthrough",
    )
    model = Pipeline(
        [("preprocess", preprocessor), ("regression", LinearRegression())]
    )
    model.fit(X_train, y_train)
    predicted = model.predict(X_test)

    metrics = {
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "mae": round(float(mean_absolute_error(y_test, predicted)), 2),
        "rmse": round(float(np.sqrt(mean_squared_error(y_test, predicted))), 2),
        "r2": round(float(r2_score(y_test, predicted)), 4),
    }
    print("\n--- Model: LinearRegression, 80/20 train/test split ---")
    print(f"Train rows: {metrics['n_train']:,}  Test rows: {metrics['n_test']:,}")
    print(f"MAE : ${metrics['mae']:,.2f}")
    print(f"RMSE: ${metrics['rmse']:,.2f}")
    print(f"R²  : {metrics['r2']}")
    # Coefficients, for the README's "what moves price" section.
    names = list(model.named_steps["preprocess"]
                 .named_transformers_["brand"]
                 .get_feature_names_out(["brand_top"]))
    names += ["age", "mileage", "salvage"]
    coefs = model.named_steps["regression"].coef_
    print("\nCoefficients (holding other features fixed):")
    for name, coef in sorted(zip(names, coefs), key=lambda t: -abs(t[1])):
        print(f"  {name}: {coef:,.2f}")
    metrics["coefficients"] = {
        name: round(float(c), 2) for name, c in zip(names, coefs)
    }
    metrics["intercept"] = round(
        float(model.named_steps["regression"].intercept_), 2)
    return metrics


# ----------------------------------------------------------------------
# Charts
# ----------------------------------------------------------------------
def make_charts(df: pd.DataFrame) -> list[str]:
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"figure.dpi": 150, "axes.grid": True,
                         "grid.alpha": 0.3})

    # 1. Price vs mileage (scatter + binned median line).
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(df["mileage"], df["price"], s=8, alpha=0.35)
    bins = [0, 25000, 50000, 100000, 200000, 500000]
    centres, medians = [], []
    for lo, hi in zip(bins[:-1], bins[1:]):
        chunk = df[(df["mileage"] > lo) & (df["mileage"] <= hi)]
        if len(chunk):
            centres.append((lo + hi) / 2)
            medians.append(chunk["price"].median())
    ax.plot(centres, medians, marker="o", linewidth=2,
            label="Median price per mileage band")
    ax.set_xlabel("Mileage (miles)")
    ax.set_ylabel("Price ($)")
    ax.set_title("Used-car price falls as mileage rises")
    ax.legend()
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "price_vs_mileage.png")
    plt.close(fig)

    # 2. Price vs age (scatter + binned median line).
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(df["age"], df["price"], s=8, alpha=0.35)
    bins = [-1, 2, 5, 10, 20, 30]
    centres, medians = [], []
    for lo, hi in zip(bins[:-1], bins[1:]):
        chunk = df[(df["age"] > lo) & (df["age"] <= hi)]
        if len(chunk):
            centres.append((lo + hi) / 2)
            medians.append(chunk["price"].median())
    ax.plot(centres, medians, marker="o", linewidth=2,
            label="Median price per age band")
    ax.set_xlabel("Age in 2020 (years)")
    ax.set_ylabel("Price ($)")
    ax.set_title("Used-car price falls as cars get older")
    ax.legend()
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "price_vs_age.png")
    plt.close(fig)

    # 3. Median price by brand (brands with at least 10 listings).
    brand_median = (df.groupby("brand")["price"].median()
                    .loc[lambda s: df.groupby("brand").size() >= 10]
                    .sort_values())
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(brand_median.index.str.title(), brand_median.values)
    for i, value in enumerate(brand_median.values):
        ax.text(value + 400, i, f"${value:,.0f}", va="center", fontsize=9)
    ax.set_xlabel("Median price ($)")
    ax.set_title("Median price by brand (brands with 10+ listings)")
    ax.set_xlim(0, max(brand_median.values) * 1.2)
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "median_price_by_brand.png")
    plt.close(fig)

    charts = sorted(p.name for p in CHARTS_DIR.glob("*.png"))
    print(f"\nCharts saved to {CHARTS_DIR}/: {charts}")
    return charts


def main() -> None:
    raw = load_data()
    cleaned = clean(raw)
    medians = explore_with_sql(cleaned)
    metrics = build_and_evaluate(cleaned)
    charts = make_charts(cleaned)

    # 1,000-row cleaned sample (random, reproducible).
    sample = cleaned.sample(n=min(1000, len(cleaned)),
                            random_state=RANDOM_STATE)
    sample.to_csv(SAMPLE_PATH, index=False)
    print(f"Sample saved: {SAMPLE_PATH} ({len(sample):,} rows)")

    results = {
        "dataset_source": DATA_URL,
        "date_accessed": "2026-11-20",
        "raw_rows": int(len(raw)),
        "cleaned_rows": int(len(cleaned)),
        "median_price_cleaned": int(cleaned["price"].median()),
        "mean_price_cleaned": round(float(cleaned["price"].mean()), 2),
        "medians": {k: {str(key): v for key, v in val.items()}
                    for k, val in medians.items()},
        "model": metrics,
        "charts": charts,
    }
    RESULTS_PATH.write_text(json.dumps(results, indent=2))
    print(f"Results saved: {RESULTS_PATH}")
    print("\nDone. Check results.json — its numbers are the ones "
          "quoted in the README.")


if __name__ == "__main__":
    main()

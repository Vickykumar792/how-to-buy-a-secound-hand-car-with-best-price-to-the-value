# Used Car Price Predictor

**Author:** Vicky Kumar — MBA, Data Analytics, University of North Alabama

## The business question

Carvana's strategy teams have to decide **what to bid for a car at auction**.
Pay too much and the margin is gone; bid too low and the car goes to
someone else. This project answers a simple version of that question:

> *Given a used car's make, model, year, mileage and title status,
> what is a fair market price — and when is a listing priced far
> enough above that fair price to flag it?*

## The recommendation (the "so what")

**Mileage and age explain most of a car's value, and the model is a
starting screen, not a final price.** Use the model's predicted price
as the anchor bid at auction. If a car's asking price is more than
about **$7,500 above the predicted price** — roughly one mean absolute
error — send it for a human review before bidding, because that is
the model's typical miss. **Never pay a clean-title price for a
salvage-title car:** salvage cars in this data are worth about
**$5,563 less** than comparable clean-title cars, and their median
price is only **$1,900** versus **$18,000** for clean-title cars.
Finally, treat the oldest, highest-mileage cars as a separate
decision: beyond 100,000 miles the median price drops to **$6,000**,
so a small pricing error there is a large share of the car's value.

## What the data actually shows

Dataset: **2,499** US used-car listings, cleaned to **2,447** rows
(52 dropped — see cleaning rules below). Median price after cleaning:
**$17,100**; mean price: **$19,140.54**.

### Price vs mileage — median price by mileage band

| Mileage | Listings | Median price |
|---|---:|---:|
| 0–25,000 miles | 746 | $24,500 |
| 25,000–50,000 miles | 958 | $16,500 |
| 50,000–100,000 miles | 457 | $13,000 |
| 100,000–200,000 miles | 256 | $6,000 |
| 200,000–500,000 miles | 30 | $4,105 |

![Price vs mileage](charts/price_vs_mileage.png)

### Price vs age — median price by age band (age in 2020)

| Age | Listings | Median price |
|---|---:|---:|
| 0–2 years | 1,334 | $20,998 |
| 3–5 years | 775 | $15,268 |
| 6–10 years | 289 | $7,300 |
| 11–20 years | 46 | $1,410 |
| 21–30 years | 3 | $25 |

![Price vs age](charts/price_vs_age.png)

The 21–30-year band has only **3 cars**, so its $25 median is not
a finding — it is a reminder that this dataset has almost no very
old cars. The real pattern is the first three rows: most of the
value is gone by age 6–10.

### Which brands are priced highest? — median price by brand

This is a **price level**, not value retention: the data is a single
snapshot, so it cannot show how one car holds value over time. It
shows which brands' listings are expensive in this market.

| Brand | Listings | Median price |
|---|---:|---:|
| BMW | 16 | $29,550 |
| Ford | 1,215 | $22,400 |
| Mercedes-Benz | 10 | $21,450 |
| Buick | 12 | $20,802 |
| Chrysler | 18 | $18,400 |
| Chevrolet | 281 | $17,800 |
| Dodge | 430 | $16,900 |
| Infiniti | 12 | $13,915 |
| Kia | 12 | $13,150 |
| GMC | 40 | $11,900 |
| Nissan | 312 | $11,450 |
| Jeep | 30 | $11,015 |
| Honda | 11 | $6,160 |
| Hyundai | 15 | $4,690 |

![Median price by brand](charts/median_price_by_brand.png)

Note the skew: **Ford alone is 1,215 of the 2,447 cleaned rows
(about half)**, mostly trucks, which is why Ford's median is high.
BMW and Mercedes-Benz sit at the top on only 16 and 10 listings,
so their medians are noisy.

## The model

**Linear regression** (scikit-learn `LinearRegression`), predicting
`price` from `age`, `mileage`, `brand` (one-hot encoded, top 8
brands, the rest grouped as "other") and a salvage-title flag.
80/20 train/test split, `random_state=42`: **1,957** training rows,
**490** test rows.

| Metric | Value (test set) |
|---|---:|
| Mean absolute error (MAE) | **$7,463.13** |
| Root mean squared error (RMSE) | **$10,282.72** |
| R² | **0.2752** |

So the model explains about **28% of the variation in price** and is
typically off by about **$7,463**. That is honest and modest — it is
good enough to screen auction bids, not good enough to set a final
price on its own.

**What moves price** (coefficients, holding the other features
fixed; brand coefficients are relative to the BMW baseline):

| Feature | Effect on predicted price |
|---|---:|
| Each extra year of age | −$734.16 |
| Each extra mile | −$0.09 (about −$90 per 1,000 miles) |
| Salvage title (vs clean title) | −$5,562.81 |
| Ford (vs BMW) | +$5,752.12 |
| Chevrolet (vs BMW) | +$4,046.06 |
| Nissan (vs BMW) | −$5,260.02 |
| Jeep (vs BMW) | −$4,410.68 |

Intercept: **$23,018.65**.

## Data source

- **Source:** <https://raw.githubusercontent.com/stat-lu/dataviz/main/data/us_cars.csv>
  (the "US Cars" dataset in Lund University's `stat-lu/dataviz`
  teaching repository; the underlying listings are the Kaggle
  "USA Cars Dataset" of US car listings).
- **Accessed:** 2026-11-20. **Size:** 255 KB, 2,499 rows, 12 columns.
- **Licence:** no licence is stated in the source repository. This
  project uses the data for learning/portfolio purposes only and
  does not redistribute it commercially.
- A copy of the raw file is included at `data/us_cars.csv` so the
  run is reproducible offline. The script re-downloads it from the
  URL above if the file is missing.

## Cleaning rules

Applied in `used_car_price_predictor.py`, in this order:

1. Drop rows with a missing price, year, mileage or brand.
2. Drop rows with price ≤ $0 or price > $200,000.
3. Drop rows with mileage < 0 or mileage > 500,000 miles.
4. Drop rows with model year before 1990 or after 2020.
5. Drop duplicate VINs (keep the first listing).

That removes **52 of 2,499 rows** (including 43 rows priced at $0
and cars listed with up to 1,017,936 miles).

**Important — the "condition" column was NOT used.** In this
dataset the column called `condition` holds the time left on the
listing ("2 days left", "21 hours left"), not the mechanical
condition of the car. Treating it as a condition score would be
wrong, so it is excluded from the model and from the charts, and
this is stated here deliberately. VIN, lot number, colour, state
and country were also dropped — they do not help predict price.

Age is defined as `2020 − year`, because 2020 is the newest model
year in the data (the listings are from around 2020, so these are
2020 prices, not 2026 prices).

## SQL exploration

`exploration.sql` holds the four exploration queries, run by the
Python script against SQLite (table `cars`). They answer:

1. Average price by mileage band.
2. Average price by age band.
3. Average price by brand (brands with 10+ listings).
4. Clean-title vs salvage-title average price.

SQLite has no `MEDIAN()` function, so the SQL reports averages;
the **exact medians quoted above are the pandas medians** computed
by the script (saved in `results.json`). Both show the same
pattern: price falls with mileage and age, and salvage titles are
worth far less (average $3,237 vs $19,939 for clean title).

## How to run it

```bash
pip install pandas scikit-learn matplotlib
python used_car_price_predictor.py
```

It prints the row counts, the SQL results, the exact medians, the
model metrics and coefficients, then writes the charts and the
sample file. All numbers in this README come from that run and
are saved in `results.json` — if you re-run it with the same
`random_state=42`, you should get the same metrics.

## Files

| File | What it is |
|---|---|
| `README.md` | This file — question, findings, model, limits |
| `used_car_price_predictor.py` | The full pipeline: load, clean, SQL, model, charts |
| `exploration.sql` | The 4 SQL exploration queries |
| `results.json` | Exact numbers from the run (row counts, medians, MAE/RMSE/R²) |
| `data/us_cars.csv` | Raw dataset (255 KB, 2,499 rows) |
| `sample_cleaned.csv` | 1,000-row random sample of the cleaned data |
| `charts/price_vs_mileage.png` | Price vs mileage + binned medians |
| `charts/price_vs_age.png` | Price vs age + binned medians |
| `charts/median_price_by_brand.png` | Median price by brand (10+ listings) |

## Limitations — what this project does not claim

- **Linear regression only.** No random forest, gradient boosting,
  or other model was tried, and no A/B testing was done. This
  project does not use R.
- **R² is 0.2752.** Age, mileage, brand and title status leave
  about 72% of price variation unexplained. Trim, engine, fuel
  type and real condition are not in this dataset, and would
  probably help — the data simply does not have them.
- **No real vehicle-condition field.** See the cleaning section:
  the source "condition" column is listing time remaining.
- **Ford-heavy, 2020 prices.** Half the cleaned rows are Fords,
  and the listings are from around 2020. Prices, and the model's
  dollar errors, should not be quoted as 2026 prices.
- **Brand medians are price levels, not retention.** Nothing here
  tracks the same car over time.
- **Listings, not sales.** These are asking prices on listings,
  not completed auction sale prices, so a bid based on them is
  an estimate, not a guaranteed sale price.
